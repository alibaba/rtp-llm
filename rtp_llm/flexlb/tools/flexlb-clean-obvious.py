"""Find unused Java imports, fields, production methods and private constructors in FlexLB.

This is a conservative source audit, not a full Java type checker. Method calls
are indexed across all modules (including tests) by method name, argument count,
resolved receiver type and argument types when unambiguous. Ambiguous or
unresolved expressions, method references, framework callbacks, custom
Jackson/Lombok property accessors, reflection strings and generated accessors
are retained conservatively so findings stay actionable.
Private constructors are matched by simple type name and argument count.
Constructor references, potential reflection and generated calls are retained.
A sole no-arg private constructor also controls default constructor visibility.
The commit hook audits the entire source tree iteratively up to --max-rounds
(default 10), masking dead declarations in memory between rounds so cascading
dead helpers, fields, private constructors and imports are caught in one run,
and breaking early once a round reports no new findings. It only reports
findings; it never edits sources on disk.
"""

import argparse
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from order_java_members import PARSER

TYPES = {
    "class_declaration",
    "interface_declaration",
    "record_declaration",
    "enum_declaration",
    "annotation_type_declaration",
}
OBJECT_METHODS = {
    ("equals", 1),
    ("hashCode", 0),
    ("toString", 0),
    ("clone", 0),
    ("finalize", 0),
}
CALLBACKS = {
    "Override",
    "Bean",
    "Autowired",
    "PostConstruct",
    "PreDestroy",
    "Scheduled",
    "EventListener",
    "GetMapping",
    "PostMapping",
    "PutMapping",
    "DeleteMapping",
    "PatchMapping",
    "RequestMapping",
    "JsonCreator",
    "JsonValue",
    "JsonProperty",
    "JsonSetter",
    "JsonGetter",
    "JsonAnyGetter",
    "JsonAnySetter",
    "SpyBean",
    "MockBean",
    "SystemStub",
    "TempDir",
    "Resource",
    "Inject",
    "Value",
}
CONSTRUCTOR_GENERATORS = {"Builder", "SuperBuilder", "Jacksonized"}
GENERATED_ACCESSORS = {"Data", "Getter", "Setter", "Value", "Builder", "SuperBuilder"}
SETTER_ANNOTATIONS = {"Data", "Setter"}
GETTER_ANNOTATIONS = {"Data", "Getter", "Value"}
NUMERIC_TYPES = {
    "byte",
    "short",
    "char",
    "int",
    "long",
    "float",
    "double",
    "Byte",
    "Short",
    "Character",
    "Integer",
    "Long",
    "Float",
    "Double",
    "Number",
}
BOOLEAN_TYPES = {"boolean", "Boolean"}
PRIMITIVE_TYPES = {
    "boolean",
    "byte",
    "short",
    "int",
    "long",
    "float",
    "double",
    "char",
    "void",
}
ITERABLE_WRAPPERS = {
    "List",
    "ArrayList",
    "LinkedList",
    "Set",
    "HashSet",
    "LinkedHashSet",
    "TreeSet",
    "SortedSet",
    "NavigableSet",
    "Collection",
    "Iterable",
    "Queue",
    "Deque",
    "ArrayDeque",
    "CopyOnWriteArrayList",
    "CopyOnWriteArraySet",
    "ConcurrentLinkedQueue",
    "BlockingQueue",
}
LEXICAL_SCOPES = {
    "block",
    "for_statement",
    "enhanced_for_statement",
    "try_with_resources_statement",
    "catch_clause",
    "if_statement",
    "while_statement",
    "switch_block_statement_group",
    "switch_rule",
    "lambda_expression",
    "method_declaration",
    "constructor_declaration",
    "compact_constructor_declaration",
    "static_initializer",
}


DEFAULT_MAX_ROUNDS = 10


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    symbol: str
    rule: str

    def __str__(self):
        return f"{self.path}:{self.line}: {self.rule}: {self.symbol}"


@dataclass(frozen=True)
class AuditReport:
    findings: list[Finding]
    rounds: int
    max_rounds_reached: bool


@dataclass(frozen=True)
class CallSite:
    path: str
    arity: int | None
    receivers: frozenset[str] | None
    arg_types: tuple[frozenset[str] | None, ...] | None


def walk(node):
    yield node
    for child in node.named_children:
        yield from walk(child)


def text(source, node):
    return source[node.start_byte : node.end_byte].decode() if node else ""


def annotations(source, node):
    modifiers = next((c for c in node.named_children if c.type == "modifiers"), None)
    return set(re.findall(r"@(?:[\w$]+\.)*([\w$]+)", text(source, modifiers)))


def has_modifier(source, node, modifier):
    modifiers = next((c for c in node.named_children if c.type == "modifiers"), None)
    if modifiers is None:
        return False
    return any(child.type == modifier for child in modifiers.children)


def owner(node):
    current = node.parent
    while current and current.type not in TYPES:
        current = current.parent
    return current


def symbol(source, node):
    names = [text(source, node.child_by_field_name("name"))]
    current = owner(node)
    while current:
        names.append(text(source, current.child_by_field_name("name")))
        current = owner(current)
    return ".".join(reversed(names))


def production(path):
    return "/src/main/" in f"/{path}" or path.startswith("tools/")


def simple_type_name(source, node):
    if node is None:
        return ""
    if node.type == "annotated_type":
        for child in reversed(node.named_children):
            if child.type not in {"marker_annotation", "annotation"}:
                return simple_type_name(source, child)
        return ""
    if node.type in {"generic_type", "superclass"}:
        return simple_type_name(source, node.named_children[0])
    if node.type in {"scoped_type_identifier", "field_access"}:
        return simple_type_name(source, node.named_children[-1])
    if node.type == "array_type":
        return ""
    return text(source, node)


def extract_element_type(source, type_node):
    """Extract element simple type for arrays and common Iterable<T> wrappers."""
    if type_node is None:
        return None
    if type_node.type == "array_type":
        elem = simple_type_name(source, type_node.child_by_field_name("element"))
        return elem or None
    if type_node.type == "generic_type":
        raw = simple_type_name(source, type_node.named_children[0])
        if raw in ITERABLE_WRAPPERS:
            type_args = next(
                (c for c in type_node.named_children if c.type == "type_arguments"),
                None,
            )
            if type_args and len(type_args.named_children) == 1:
                arg = type_args.named_children[0]
                if arg.type != "wildcard":
                    elem = simple_type_name(source, arg)
                    return elem or None
    return None


def argument_nodes(arg_list):
    if arg_list is None:
        return []
    return [
        child
        for child in arg_list.named_children
        if child.type not in {"line_comment", "block_comment"}
    ]


def count_arguments(node):
    return len(argument_nodes(node))


def method_signature(source, node, tparams, external_types=()):
    """Return (arity, varargs, param_types) where each param type is simple name or None."""
    parameters = node.child_by_field_name("parameters")
    if parameters is None:
        return 0, False, ()
    param_types = []
    varargs = False
    for child in parameters.named_children:
        if child.type == "formal_parameter":
            ptype = simple_type_name(source, child.child_by_field_name("type"))
            param_types.append(
                qualify_type(ptype, external_types)
                if ptype and ptype not in tparams
                else None
            )
        elif child.type == "spread_parameter":
            varargs = True
            tchild = next(
                (
                    c
                    for c in child.named_children
                    if c.type not in {"modifiers", "variable_declarator"}
                ),
                None,
            )
            ptype = simple_type_name(source, tchild)
            param_types.append(
                qualify_type(ptype, external_types)
                if ptype and ptype not in tparams
                else None
            )
    return len(param_types), varargs, tuple(param_types)


def type_parameter_names(source, node):
    params = set()
    type_params = node.child_by_field_name("type_parameters")
    if type_params is None:
        type_params = next(
            (c for c in node.named_children if c.type == "type_parameters"), None
        )
    if type_params is not None:
        for tp in type_params.named_children:
            if tp.type == "type_parameter":
                ident = next(
                    (c for c in tp.named_children if c.type == "type_identifier"), None
                )
                if ident:
                    params.add(text(source, ident))
    return params


def collect_direct_supertypes(source, type_node):
    supertypes = set()
    superclass = type_node.child_by_field_name("superclass")
    if superclass is not None:
        name = simple_type_name(source, superclass)
        if name:
            supertypes.add(name)
    for child in type_node.named_children:
        if child.type in {"super_interfaces", "extends_interfaces"}:
            for item in walk(child):
                if item.type == "type_list":
                    for iface in item.named_children:
                        name = simple_type_name(source, iface)
                        if name:
                            supertypes.add(name)
                    break
    return supertypes


def compute_closure(graph, start):
    visited = set()
    stack = list(graph.get(start, ()))
    while stack:
        item = stack.pop()
        if item not in visited:
            visited.add(item)
            stack.extend(graph.get(item, ()))
    return visited


def file_package(source, nodes):
    for node in nodes:
        if node.type == "package_declaration":
            return re.sub(r"^package\s+", "", text(source, node).strip()).rstrip(
                "; \t\r\n"
            )
    return ""


def collect_repo_package_types(parsed):
    """Map each declared repo package to the simple type names declared in it."""
    package_types = defaultdict(set)
    nested_types = defaultdict(set)
    file_pkgs = {}
    for path, (source, nodes) in parsed.items():
        pkg = file_package(source, nodes)
        file_pkgs[path] = pkg
        for node in nodes:
            if node.type not in TYPES:
                continue
            tname = text(source, node.child_by_field_name("name"))
            if not tname:
                continue
            package_types[pkg].add(tname)
            enc = owner(node)
            if enc is not None:
                enc_name = text(source, enc.child_by_field_name("name"))
                if enc_name:
                    nested_types[enc_name].add(tname)
    return file_pkgs, package_types, nested_types


def collect_file_imports(path, source, nodes, file_pkgs, package_types, nested_types):
    """Return (static_explicit, static_wildcards, external_type_imports)."""
    repo_packages = set(package_types.keys())
    pkg = file_pkgs[path]
    visible_repo_types = set(package_types.get(pkg, set()))
    explicit = defaultdict(set)
    wildcards = set()
    external_types = set()
    has_external_wildcard = False
    local_types = {
        text(source, n.child_by_field_name("name")) for n in nodes if n.type in TYPES
    }
    for node in nodes:
        if node.type != "import_declaration":
            continue
        decl = text(source, node).strip()
        if re.match(r"^import\s+static\s+", decl):
            body = re.sub(r"^import\s+static\s+", "", decl).rstrip("; \t\r\n")
            if body.endswith(".*"):
                parts = body[:-2].split(".")
                if parts:
                    wildcards.add(parts[-1])
                    visible_repo_types.update(nested_types.get(parts[-1], set()))
            else:
                parts = body.split(".")
                if len(parts) >= 2:
                    explicit[parts[-1]].add(parts[-2])
                    visible_repo_types.add(parts[-1])
            continue
        body = re.sub(r"^import\s+", "", decl).rstrip("; \t\r\n")
        if body.endswith(".*"):
            prefix = body[:-2]
            if prefix in package_types:
                visible_repo_types.update(package_types[prefix])
            elif any(prefix.startswith(rp + ".") for rp in repo_packages if rp):
                owner_simple = prefix.rsplit(".", 1)[-1]
                visible_repo_types.update(nested_types.get(owner_simple, set()))
            else:
                has_external_wildcard = True
            continue
        if "." not in body:
            continue
        imp_pkg, simple = body.rsplit(".", 1)
        if simple in local_types:
            continue
        in_repo = imp_pkg in repo_packages or any(
            imp_pkg.startswith(rp + ".") for rp in repo_packages if rp
        )
        if in_repo:
            visible_repo_types.add(simple)
            visible_repo_types.update(nested_types.get(simple, set()))
        else:
            external_types.add(simple)
    if has_external_wildcard:
        # Any repo type from another package not visible here can be shadowed by an
        # external wildcard import (e.g., java.lang.reflect.* supplying Type).
        all_repo_types = (
            set().union(*package_types.values()) if package_types else set()
        )
        external_types.update(all_repo_types - visible_repo_types)
    return explicit, wildcards, external_types


def qualify_type(name, external_types):
    if not name:
        return ""
    if name in external_types:
        return f"ext:{name}"
    return name


def build_type_index(parsed, file_imports):
    """Build conservative repo-wide type hierarchy, field types and return types."""
    known_types = set()
    direct_supertypes = defaultdict(set)
    direct_subtypes = defaultdict(set)
    field_types = defaultdict(lambda: defaultdict(set))
    field_elem_types = defaultdict(lambda: defaultdict(set))
    method_return_types = defaultdict(lambda: defaultdict(set))
    method_elem_return_types = defaultdict(lambda: defaultdict(set))
    record_components = defaultdict(set)
    declared_fields = defaultdict(set)
    enum_constants = defaultdict(set)

    for path, (source, nodes) in parsed.items():
        external_types = file_imports[path][2]
        for node in nodes:
            if node.type not in TYPES:
                continue
            type_name = text(source, node.child_by_field_name("name"))
            if not type_name:
                continue
            known_types.add(type_name)
            class_tparams = type_parameter_names(source, node)
            for sup in collect_direct_supertypes(source, node):
                qsup = qualify_type(sup, external_types)
                direct_supertypes[type_name].add(qsup)
                direct_subtypes[qsup].add(type_name)

            if node.type == "enum_declaration":
                ebody = node.child_by_field_name("body")
                if ebody is not None:
                    for item in ebody.named_children:
                        if item.type == "enum_constant":
                            cname = text(source, item.child_by_field_name("name"))
                            if cname:
                                enum_constants[type_name].add(cname)

            if node.type == "record_declaration":
                params = node.child_by_field_name("parameters")
                if params is not None:
                    for fp in params.named_children:
                        if fp.type == "formal_parameter":
                            cname = text(source, fp.child_by_field_name("name"))
                            ctype_node = fp.child_by_field_name("type")
                            ctype = simple_type_name(source, ctype_node)
                            if cname:
                                record_components[type_name].add(cname)
                                declared_fields[node].add(cname)
                                if ctype and ctype not in class_tparams:
                                    qtype = qualify_type(ctype, external_types)
                                    field_types[type_name][cname].add(qtype)
                                    method_return_types[type_name][cname].add(qtype)
                                else:
                                    field_types[type_name][cname].add(None)
                                    method_return_types[type_name][cname].add(None)
                                elem = extract_element_type(source, ctype_node)
                                if elem and elem not in class_tparams:
                                    qelem = qualify_type(elem, external_types)
                                    field_elem_types[type_name][cname].add(qelem)
                                    method_elem_return_types[type_name][cname].add(
                                        qelem
                                    )

            body = node.child_by_field_name("body")
            if body is None:
                continue
            for member in body.named_children:
                if member.type == "field_declaration":
                    ftype_node = member.child_by_field_name("type")
                    ftype = simple_type_name(source, ftype_node)
                    elem = extract_element_type(source, ftype_node)
                    resolved = (
                        qualify_type(ftype, external_types)
                        if ftype and ftype not in class_tparams and ftype != "var"
                        else None
                    )
                    for var_decl in member.named_children:
                        if var_decl.type == "variable_declarator":
                            fname = text(source, var_decl.child_by_field_name("name"))
                            if fname:
                                declared_fields[node].add(fname)
                                field_types[type_name][fname].add(resolved)
                                if elem and elem not in class_tparams:
                                    field_elem_types[type_name][fname].add(
                                        qualify_type(elem, external_types)
                                    )
                elif member.type == "method_declaration":
                    mname = text(source, member.child_by_field_name("name"))
                    if not mname:
                        continue
                    method_tparams = class_tparams | type_parameter_names(
                        source, member
                    )
                    rtype_node = member.child_by_field_name("type")
                    rtype = simple_type_name(source, rtype_node)
                    elem = extract_element_type(source, rtype_node)
                    resolved = (
                        qualify_type(rtype, external_types)
                        if rtype
                        and rtype not in method_tparams
                        and rtype not in PRIMITIVE_TYPES
                        else None
                    )
                    method_return_types[type_name][mname].add(resolved)
                    if elem and elem not in method_tparams:
                        method_elem_return_types[type_name][mname].add(
                            qualify_type(elem, external_types)
                        )

    ancestors = {t: compute_closure(direct_supertypes, t) for t in known_types}
    descendants = {t: compute_closure(direct_subtypes, t) for t in known_types}
    has_external_ancestor = {
        t: any(anc not in known_types for anc in ancestors[t]) for t in known_types
    }
    return {
        "known_types": known_types,
        "direct_supertypes": direct_supertypes,
        "ancestors": ancestors,
        "descendants": descendants,
        "has_external_ancestor": has_external_ancestor,
        "field_types": field_types,
        "field_elem_types": field_elem_types,
        "method_return_types": method_return_types,
        "method_elem_return_types": method_elem_return_types,
        "record_components": record_components,
        "declared_fields": declared_fields,
        "enum_constants": enum_constants,
    }


def lookup_member_type(type_index, receiver_types, member_map, name):
    """Resolve a field or method return type across receiver_types and their ancestors."""
    if not receiver_types:
        return None
    candidates = set()
    for rtype in receiver_types:
        search = {rtype} | type_index["ancestors"].get(rtype, set())
        for candidate_owner in search:
            found = member_map.get(candidate_owner, {}).get(name)
            if found:
                candidates.update(found)
    if not candidates or None in candidates:
        return None
    return frozenset(candidates)


def build_var_binding_type(
    source,
    type_node,
    value_node,
    var_env,
    elem_env,
    tparams,
    type_index,
    enclosing,
    external_types,
):
    """Resolve variable type and optional element type from declaration or initializer."""
    raw = simple_type_name(source, type_node)
    if raw and raw != "var":
        if raw in tparams:
            return None, None
        elem = extract_element_type(source, type_node)
        elem_set = (
            frozenset({qualify_type(elem, external_types)})
            if elem and elem not in tparams
            else None
        )
        return frozenset({qualify_type(raw, external_types)}), elem_set
    if raw == "var" and value_node is not None:
        vtype = resolve_expr_types(
            source,
            value_node,
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
        velem = resolve_expr_elem_types(
            source,
            value_node,
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
        return vtype, velem
    return None, None


def resolve_expr_elem_types(
    source, expr, var_env, elem_env, tparams, type_index, enclosing, external_types
):
    if expr is None:
        return None
    if expr.type == "parenthesized_expression" and expr.named_children:
        return resolve_expr_elem_types(
            source,
            expr.named_children[0],
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
    if expr.type == "identifier":
        ident = text(source, expr)
        if ident in elem_env:
            return elem_env[ident]
        return lookup_member_type(
            type_index, enclosing, type_index["field_elem_types"], ident
        )
    if expr.type == "field_access":
        obj = expr.child_by_field_name("object")
        field = text(source, expr.child_by_field_name("field"))
        obj_types = resolve_expr_types(
            source,
            obj,
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
        return lookup_member_type(
            type_index, obj_types, type_index["field_elem_types"], field
        )
    if expr.type == "method_invocation":
        obj = expr.child_by_field_name("object")
        mname = text(source, expr.child_by_field_name("name"))
        obj_types = (
            enclosing
            if obj is None
            else resolve_expr_types(
                source,
                obj,
                var_env,
                elem_env,
                tparams,
                type_index,
                enclosing,
                external_types,
            )
        )
        return lookup_member_type(
            type_index, obj_types, type_index["method_elem_return_types"], mname
        )
    return None


def resolve_expr_types(
    source, expr, var_env, elem_env, tparams, type_index, enclosing, external_types
):
    """Conservatively resolve expression static types; returns None when uncertain."""
    if expr is None:
        return None
    kind = expr.type
    if kind == "parenthesized_expression" and expr.named_children:
        return resolve_expr_types(
            source,
            expr.named_children[0],
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
    if kind == "string_literal":
        return frozenset({"String"})
    if kind in {
        "decimal_integer_literal",
        "hex_integer_literal",
        "octal_integer_literal",
        "binary_integer_literal",
        "decimal_floating_point_literal",
        "hex_floating_point_literal",
        "character_literal",
    }:
        return frozenset({"int"})
    if kind in {"true", "false"}:
        return frozenset({"boolean"})
    if kind == "null_literal":
        return None
    if kind == "this":
        return frozenset({enclosing[0]}) if enclosing else None
    if kind == "super":
        if not enclosing:
            return None
        supers = type_index["direct_supertypes"].get(enclosing[0], set())
        return frozenset(supers) if supers else None
    if kind == "object_creation_expression":
        created = simple_type_name(source, expr.child_by_field_name("type"))
        if created and created not in tparams:
            return frozenset({qualify_type(created, external_types)})
        return None
    if kind == "cast_expression":
        casted = simple_type_name(source, expr.child_by_field_name("type"))
        if casted and casted not in tparams:
            return frozenset({qualify_type(casted, external_types)})
        return None
    if kind == "ternary_expression":
        consequence = resolve_expr_types(
            source,
            expr.child_by_field_name("consequence"),
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
        alternative = resolve_expr_types(
            source,
            expr.child_by_field_name("alternative"),
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
        if consequence is None or alternative is None:
            return None
        return consequence | alternative
    if kind == "identifier":
        ident = text(source, expr)
        if ident in var_env:
            return var_env[ident]
        field_t = lookup_member_type(
            type_index, enclosing, type_index["field_types"], ident
        )
        if field_t is not None:
            return field_t
        for enc in enclosing:
            if ident in type_index["enum_constants"].get(enc, set()):
                return frozenset({enc})
        if ident in type_index["known_types"] or (
            len(ident) > 1 and ident[0].isupper() and not ident.isupper()
        ):
            if ident not in tparams:
                return frozenset({qualify_type(ident, external_types)})
        return None
    if kind == "field_access":
        obj = expr.child_by_field_name("object")
        field = text(source, expr.child_by_field_name("field"))
        if field == "this":
            outer = simple_type_name(source, obj)
            return frozenset({outer}) if outer else None
        obj_types = resolve_expr_types(
            source,
            obj,
            var_env,
            elem_env,
            tparams,
            type_index,
            enclosing,
            external_types,
        )
        if obj_types is not None:
            enum_matches = {
                t
                for t in obj_types
                if field in type_index["enum_constants"].get(t, set())
            }
            if enum_matches:
                return frozenset(enum_matches)
            resolved = lookup_member_type(
                type_index, obj_types, type_index["field_types"], field
            )
            if resolved is not None:
                return resolved
        if field in type_index["known_types"] and field not in tparams:
            return frozenset({qualify_type(field, external_types)})
        return None
    if kind == "scoped_type_identifier":
        scoped = simple_type_name(source, expr)
        return (
            frozenset({qualify_type(scoped, external_types)})
            if scoped and scoped not in tparams
            else None
        )
    if kind == "method_invocation":
        obj = expr.child_by_field_name("object")
        mname = text(source, expr.child_by_field_name("name"))
        obj_types = (
            enclosing
            if obj is None
            else resolve_expr_types(
                source,
                obj,
                var_env,
                elem_env,
                tparams,
                type_index,
                enclosing,
                external_types,
            )
        )
        return lookup_member_type(
            type_index, obj_types, type_index["method_return_types"], mname
        )
    return None


def collect_calls_in_file(path, source, root, file_import_info, type_index, calls):
    """Walk AST lexically to collect CallSites with conservative receiver/argument types."""
    static_explicit, static_wildcards, external_types = file_import_info

    def bind_formal_params(params_node, var_env, elem_env, tparams, enclosing):
        if params_node is None:
            return
        for param in params_node.named_children:
            if param.type == "formal_parameter":
                pname = text(source, param.child_by_field_name("name"))
                ptype, pelem = build_var_binding_type(
                    source,
                    param.child_by_field_name("type"),
                    None,
                    var_env,
                    elem_env,
                    tparams,
                    type_index,
                    enclosing,
                    external_types,
                )
                if pname:
                    var_env[pname] = ptype
                    if pelem is not None:
                        elem_env[pname] = pelem
            elif param.type == "spread_parameter":
                vdecl = next(
                    (
                        c
                        for c in param.named_children
                        if c.type == "variable_declarator"
                    ),
                    None,
                )
                pname = text(source, vdecl.child_by_field_name("name")) if vdecl else ""
                if pname:
                    var_env[pname] = None

    def bind_patterns(node, var_env, tparams):
        for child in walk(node):
            if child.type == "instanceof_expression":
                pname = text(source, child.child_by_field_name("name"))
                ptype = simple_type_name(source, child.child_by_field_name("right"))
                if pname:
                    var_env[pname] = (
                        frozenset({qualify_type(ptype, external_types)})
                        if ptype and ptype not in tparams
                        else None
                    )
            elif child.type == "type_pattern":
                ident = next(
                    (c for c in child.named_children if c.type == "identifier"), None
                )
                tchild = child.named_children[0] if child.named_children else None
                pname = text(source, ident)
                ptype = simple_type_name(source, tchild)
                if pname:
                    var_env[pname] = (
                        frozenset({qualify_type(ptype, external_types)})
                        if ptype and ptype not in tparams
                        else None
                    )

    def visit(node, var_env, elem_env, tparams, enclosing, enc_method):
        kind = node.type

        if kind in TYPES:
            tname = text(source, node.child_by_field_name("name"))
            next_enclosing = (tname, *enclosing) if tname else enclosing
            next_tparams = tparams | type_parameter_names(source, node)
            next_vars = dict(var_env)
            next_elems = dict(elem_env)
            for child in node.named_children:
                visit(
                    child,
                    next_vars,
                    next_elems,
                    next_tparams,
                    next_enclosing,
                    None,
                )
            return

        if kind == "object_creation_expression":
            anon_body = next(
                (c for c in node.named_children if c.type == "class_body"), None
            )
            if anon_body is not None:
                anon_type = simple_type_name(source, node.child_by_field_name("type"))
                qanon = qualify_type(anon_type, external_types)
                next_enclosing = (qanon, *enclosing) if qanon else enclosing
                for child in node.named_children:
                    if child is anon_body:
                        visit(
                            child,
                            dict(var_env),
                            dict(elem_env),
                            tparams,
                            next_enclosing,
                            None,
                        )
                    else:
                        visit(child, var_env, elem_env, tparams, enclosing, enc_method)
                return

        if kind in {"method_declaration", "constructor_declaration"}:
            next_tparams = tparams | type_parameter_names(source, node)
            next_vars = dict(var_env)
            next_elems = dict(elem_env)
            bind_formal_params(
                node.child_by_field_name("parameters"),
                next_vars,
                next_elems,
                next_tparams,
                enclosing,
            )
            next_method = (
                (
                    text(source, node.child_by_field_name("name")),
                    method_signature(source, node, next_tparams, external_types)[0],
                )
                if kind == "method_declaration"
                else None
            )
            for child in node.named_children:
                visit(
                    child,
                    next_vars,
                    next_elems,
                    next_tparams,
                    enclosing,
                    next_method,
                )
            return

        if kind == "lambda_expression":
            next_vars = dict(var_env)
            next_elems = dict(elem_env)
            params = node.child_by_field_name("parameters")
            if params is not None:
                if params.type == "identifier":
                    next_vars[text(source, params)] = None
                elif params.type == "inferred_parameters":
                    for ident in params.named_children:
                        if ident.type == "identifier":
                            next_vars[text(source, ident)] = None
                else:
                    bind_formal_params(
                        params, next_vars, next_elems, tparams, enclosing
                    )
            for child in node.named_children:
                visit(child, next_vars, next_elems, tparams, enclosing, enc_method)
            return

        if kind == "local_variable_declaration":
            type_node = node.child_by_field_name("type")
            for child in node.named_children:
                if child.type == "variable_declarator":
                    val = child.child_by_field_name("value")
                    if val is not None:
                        visit(val, var_env, elem_env, tparams, enclosing, enc_method)
                    vname = text(source, child.child_by_field_name("name"))
                    if vname:
                        vtype, velem = build_var_binding_type(
                            source,
                            type_node,
                            val,
                            var_env,
                            elem_env,
                            tparams,
                            type_index,
                            enclosing,
                            external_types,
                        )
                        var_env[vname] = vtype
                        if velem is not None:
                            elem_env[vname] = velem
                else:
                    visit(child, var_env, elem_env, tparams, enclosing, enc_method)
            return

        if kind == "enhanced_for_statement":
            next_vars = dict(var_env)
            next_elems = dict(elem_env)
            val = node.child_by_field_name("value")
            if val is not None:
                visit(val, var_env, elem_env, tparams, enclosing, enc_method)
            vname = text(source, node.child_by_field_name("name"))
            type_node = node.child_by_field_name("type")
            raw = simple_type_name(source, type_node)
            if vname:
                if raw and raw != "var" and raw not in tparams:
                    next_vars[vname] = frozenset({qualify_type(raw, external_types)})
                    elem = extract_element_type(source, type_node)
                    if elem and elem not in tparams:
                        next_elems[vname] = frozenset(
                            {qualify_type(elem, external_types)}
                        )
                elif raw == "var":
                    next_vars[vname] = resolve_expr_elem_types(
                        source,
                        val,
                        var_env,
                        elem_env,
                        tparams,
                        type_index,
                        enclosing,
                        external_types,
                    )
                else:
                    next_vars[vname] = None
            body = node.child_by_field_name("body")
            if body is not None:
                visit(body, next_vars, next_elems, tparams, enclosing, enc_method)
            return

        if kind == "catch_clause":
            next_vars = dict(var_env)
            next_elems = dict(elem_env)
            param = next(
                (c for c in node.named_children if c.type == "catch_formal_parameter"),
                None,
            )
            if param is not None:
                pname = text(source, param.child_by_field_name("name"))
                ctype_node = next(
                    (c for c in param.named_children if c.type == "catch_type"), None
                )
                ctypes = (
                    frozenset(
                        qualify_type(simple_type_name(source, c), external_types)
                        for c in ctype_node.named_children
                        if simple_type_name(source, c)
                    )
                    if ctype_node is not None
                    else frozenset()
                )
                if pname:
                    next_vars[pname] = ctypes or None
            for child in node.named_children:
                visit(child, next_vars, next_elems, tparams, enclosing, enc_method)
            return

        if kind == "resource":
            val = node.child_by_field_name("value")
            if val is not None:
                visit(val, var_env, elem_env, tparams, enclosing, enc_method)
            vname = text(source, node.child_by_field_name("name"))
            if vname:
                vtype, velem = build_var_binding_type(
                    source,
                    node.child_by_field_name("type"),
                    val,
                    var_env,
                    elem_env,
                    tparams,
                    type_index,
                    enclosing,
                    external_types,
                )
                var_env[vname] = vtype
                if velem is not None:
                    elem_env[vname] = velem
            return

        if kind in LEXICAL_SCOPES:
            next_vars = dict(var_env)
            next_elems = dict(elem_env)
            if kind in {"if_statement", "while_statement"}:
                cond = node.child_by_field_name("condition")
                if cond is not None:
                    bind_patterns(cond, next_vars, tparams)
            elif kind in {"switch_rule", "switch_block_statement_group"}:
                for child in node.named_children:
                    if child.type == "switch_label":
                        bind_patterns(child, next_vars, tparams)
            for child in node.named_children:
                visit(child, next_vars, next_elems, tparams, enclosing, enc_method)
            return

        if kind == "method_invocation":
            name = text(source, node.child_by_field_name("name"))
            args = argument_nodes(node.child_by_field_name("arguments"))
            arity = len(args)
            receiver_node = node.child_by_field_name("object")
            receiver_text = text(source, receiver_node)
            is_self_recursion = (
                receiver_text in {"", "this"}
                and enc_method is not None
                and enc_method[0] == name
                and enc_method[1] == arity
            )
            if not is_self_recursion:
                if receiver_node is None:
                    imported = static_explicit.get(name, set()) | static_wildcards
                    cand = set(enclosing) | imported
                    receivers = frozenset(cand) if cand else None
                else:
                    receivers = resolve_expr_types(
                        source,
                        receiver_node,
                        var_env,
                        elem_env,
                        tparams,
                        type_index,
                        enclosing,
                        external_types,
                    )
                arg_types = tuple(
                    resolve_expr_types(
                        source,
                        arg,
                        var_env,
                        elem_env,
                        tparams,
                        type_index,
                        enclosing,
                        external_types,
                    )
                    for arg in args
                )
                calls[name].add(CallSite(path, arity, receivers, arg_types))

        elif kind == "method_reference":
            if node.children and node.children[-1].type == "new":
                return
            identifiers = [c for c in node.named_children if c.type == "identifier"]
            if identifiers:
                name = text(source, identifiers[-1])
                ref_receiver = node.named_children[0]
                if ref_receiver is identifiers[-1]:
                    receivers = None
                else:
                    receivers = resolve_expr_types(
                        source,
                        ref_receiver,
                        var_env,
                        elem_env,
                        tparams,
                        type_index,
                        enclosing,
                        external_types,
                    )
                calls[name].add(CallSite(path, None, receivers, None))

        for child in node.named_children:
            visit(child, var_env, elem_env, tparams, enclosing, enc_method)

    visit(root, {}, {}, set(), (), None)


def arg_compatible(arg_type_set, param_type, type_index):
    if param_type is None or param_type == "Object" or arg_type_set is None:
        return True
    known = type_index["known_types"]
    if param_type in NUMERIC_TYPES:
        return any(a in NUMERIC_TYPES or a == "Object" for a in arg_type_set)
    if param_type in BOOLEAN_TYPES:
        return any(a in BOOLEAN_TYPES or a == "Object" for a in arg_type_set)
    for atype in arg_type_set:
        if atype == "Object" or atype == param_type:
            return True
        if atype in NUMERIC_TYPES or atype in BOOLEAN_TYPES:
            continue
        if param_type in known and atype in known:
            if param_type in type_index["ancestors"].get(atype, set()):
                return True
        elif param_type not in known and atype in known:
            if param_type in type_index["ancestors"].get(atype, set()) or type_index[
                "has_external_ancestor"
            ].get(atype, False):
                return True
        elif param_type not in known and atype not in known:
            return True
    return False


def call_matches_method(call, owner_name, arity, varargs, param_types, type_index):
    if call.arity is not None:
        if varargs:
            if call.arity < arity - 1:
                return False
        elif call.arity != arity:
            return False
    if call.receivers is not None and owner_name:
        known = type_index["known_types"]
        ancestors = type_index["ancestors"].get(owner_name, set())
        descendants = type_index["descendants"].get(owner_name, set())
        external_owner = type_index["has_external_ancestor"].get(owner_name, False)
        if not any(
            rtype == "Object"
            or rtype == owner_name
            or rtype in ancestors
            or rtype in descendants
            or (rtype not in known and external_owner)
            for rtype in call.receivers
        ):
            return False
    if call.arg_types is not None and param_types:
        fixed = arity - 1 if varargs else arity
        for idx in range(fixed):
            if not arg_compatible(call.arg_types[idx], param_types[idx], type_index):
                return False
    return True


def is_custom_property_accessor(source, node, container, name, arity, type_index):
    """Retain custom Lombok/Jackson property accessors overriding generated getters/setters."""
    if container is None or not has_modifier(source, node, "public"):
        return False
    class_ann = annotations(source, container)
    if not (class_ann & (SETTER_ANNOTATIONS | GETTER_ANNOTATIONS)):
        return False
    fields = type_index["declared_fields"].get(container, set())
    if not fields:
        return False
    if (
        arity == 1
        and name.startswith("set")
        and len(name) > 3
        and name[3].isupper()
        and (class_ann & SETTER_ANNOTATIONS)
    ):
        field = name[3].lower() + name[4:]
        return field in fields
    if arity == 0 and (class_ann & GETTER_ANNOTATIONS):
        if name.startswith("get") and len(name) > 3 and name[3].isupper():
            field = name[3].lower() + name[4:]
            return field in fields
        if name.startswith("is") and len(name) > 2 and name[2].isupper():
            field = name[2].lower() + name[3:]
            return field in fields
    return False


def mask_spans(source, spans):
    """Blank byte ranges with spaces while preserving line breaks and offsets."""
    if not spans:
        return source
    buf = bytearray(source)
    for start, end in spans:
        for i in range(start, end):
            if buf[i] not in (10, 13):
                buf[i] = 32
    return bytes(buf)


def declaration_span(source, node):
    """Return (start_byte, end_byte) for a member declaration plus attached Javadoc."""
    start = node.start_byte
    prev = node.prev_sibling
    if prev is not None and prev.type == "block_comment":
        comment = text(source, prev)
        if comment.startswith("/**") and not source[prev.end_byte : start].strip():
            start = prev.start_byte
    return (start, node.end_byte)


def field_removal_spans(source, field_node, dead_variables):
    """Return syntax-preserving byte spans to blank unused declarators in a field."""
    declarators = [
        c for c in field_node.named_children if c.type == "variable_declarator"
    ]
    if len(dead_variables) == len(declarators):
        return [declaration_span(source, field_node)]
    dead_ids = {id(v) for v in dead_variables}
    spans = []
    for idx, decl in enumerate(declarators):
        if id(decl) not in dead_ids:
            continue
        has_surviving_after = any(
            id(later) not in dead_ids for later in declarators[idx + 1 :]
        )
        if has_surviving_after:
            end = decl.end_byte
            sib = decl.next_sibling
            while sib is not None and sib.type != ",":
                sib = sib.next_sibling
            if sib is not None:
                end = sib.end_byte
            spans.append((decl.start_byte, end))
        else:
            start = decl.start_byte
            sib = decl.prev_sibling
            while sib is not None and sib.type != ",":
                sib = sib.prev_sibling
            if sib is not None:
                start = sib.start_byte
            spans.append((start, decl.end_byte))
    return spans


def _audit_single_round(roots, parsed, original_method_counts):
    calls = defaultdict(set)
    constructor_calls = defaultdict(set)
    indirect_construction = set()
    strings = defaultdict(set)
    findings = []
    removal_spans = defaultdict(list)

    for path, (source, nodes) in parsed.items():
        for node in nodes:
            if node.type == "object_creation_expression":
                name = simple_type_name(source, node.child_by_field_name("type"))
                arity = count_arguments(node.child_by_field_name("arguments"))
                constructor_calls[name].add((path, arity))
            elif node.type == "explicit_constructor_invocation":
                container = owner(node)
                target = text(source, node.child_by_field_name("constructor"))
                if target == "this":
                    name = text(source, container.child_by_field_name("name"))
                else:
                    name = simple_type_name(
                        source, container.child_by_field_name("superclass")
                    )
                arity = count_arguments(node.child_by_field_name("arguments"))
                constructor_calls[name].add((path, arity))
            elif node.type == "class_declaration":
                # A subclass can invoke a no-arg superclass constructor implicitly.
                superclass = simple_type_name(
                    source, node.child_by_field_name("superclass")
                )
                if superclass:
                    constructor_calls[superclass].add((path, 0))
            elif node.type == "class_literal":
                # Class literals can pass the type to reflection or a framework.
                indirect_construction.add(
                    simple_type_name(source, node.named_children[0])
                )
            elif node.type == "method_reference" and node.children[-1].type == "new":
                indirect_construction.add(
                    simple_type_name(source, node.named_children[0])
                )
            elif node.type == "string_literal":
                value = text(source, node)[1:-1]
                indirect_construction.add(re.split(r"[.$]", value)[-1])
                if production(path):
                    strings[value].add(path)

    file_pkgs, package_types, nested_types = collect_repo_package_types(parsed)
    file_imports = {
        path: collect_file_imports(
            path, source, nodes, file_pkgs, package_types, nested_types
        )
        for path, (source, nodes) in parsed.items()
    }
    type_index = build_type_index(parsed, file_imports)
    for path, (source, _nodes) in parsed.items():
        collect_calls_in_file(
            path, source, roots[path], file_imports[path], type_index, calls
        )

    for path, (source, nodes) in parsed.items():
        external_types = file_imports[path][2]
        imports = [n for n in nodes if n.type == "import_declaration"]
        import_spans = [(i.start_byte, i.end_byte) for i in imports]
        max_import_end = max((end for _, end in import_spans), default=-1)
        names = Counter()
        for n in nodes:
            if n.type not in {"identifier", "type_identifier"}:
                continue
            if n.start_byte < max_import_end and any(
                start <= n.start_byte < end for start, end in import_spans
            ):
                continue
            names[text(source, n)] += 1
        # Imports referenced by Javadoc links are meaningful to javadoc/doclint.
        docs = "\n".join(text(source, n) for n in nodes if n.type == "block_comment")
        for node in imports:
            declaration = text(source, node)
            if "*" in declaration:
                continue
            name = declaration.rstrip("; ").rsplit(".", 1)[-1]
            if not names[name] and not re.search(r"\b" + re.escape(name) + r"\b", docs):
                findings.append(
                    Finding(path, node.start_point.row + 1, name, "unused-import")
                )
                removal_spans[path].append((node.start_byte, node.end_byte))

        method_counts = original_method_counts[path]

        for node in nodes:
            if node.type == "field_declaration":
                container = owner(node)
                field_annotations = annotations(source, node)
                class_annotations = (
                    annotations(source, container) if container else set()
                )
                if (field_annotations | class_annotations) & (
                    GENERATED_ACCESSORS | CALLBACKS
                ):
                    continue
                if not has_modifier(source, node, "private"):
                    continue
                dead_variables = []
                for variable in (
                    c for c in node.named_children if c.type == "variable_declarator"
                ):
                    name = text(source, variable.child_by_field_name("name"))
                    if name == "serialVersionUID" or name in strings:
                        continue
                    if names[name] == 1:
                        findings.append(
                            Finding(
                                path,
                                variable.start_point.row + 1,
                                symbol(source, variable),
                                "unused-private-field",
                            )
                        )
                        dead_variables.append(variable)
                if dead_variables:
                    removal_spans[path].extend(
                        field_removal_spans(source, node, dead_variables)
                    )

            if node.type == "constructor_declaration" and production(path):
                container = owner(node)
                name = text(source, node.child_by_field_name("name"))
                if (
                    container.type != "class_declaration"
                    or not has_modifier(source, node, "private")
                    or (annotations(source, node) | annotations(source, container))
                    & (CALLBACKS | CONSTRUCTOR_GENERATORS)
                    or name in indirect_construction
                ):
                    continue
                arity, varargs, _ = method_signature(source, node, set())
                if arity == 0:
                    has_other_live_ctor = False
                    for sibling in node.parent.named_children:
                        if sibling == node or sibling.type != "constructor_declaration":
                            continue
                        if not has_modifier(source, sibling, "private") or (
                            annotations(source, sibling)
                            | annotations(source, container)
                        ) & (CALLBACKS | CONSTRUCTOR_GENERATORS):
                            has_other_live_ctor = True
                            break
                        sib_arity, sib_varargs, _ = method_signature(
                            source, sibling, set()
                        )
                        if any(
                            caller == path
                            and (
                                arguments == sib_arity
                                or (sib_varargs and arguments >= sib_arity - 1)
                            )
                            for caller, arguments in constructor_calls[name]
                        ):
                            has_other_live_ctor = True
                            break
                    if not has_other_live_ctor:
                        continue
                # Direct access to a private constructor stays within its source file.
                if not any(
                    caller == path
                    and (arguments == arity or (varargs and arguments >= arity - 1))
                    for caller, arguments in constructor_calls[name]
                ):
                    findings.append(
                        Finding(
                            path,
                            node.start_point.row + 1,
                            f"{symbol(source, node)}/{arity}",
                            "unused-private-constructor",
                        )
                    )
                    removal_spans[path].append(declaration_span(source, node))
                continue

            if node.type != "method_declaration" or not production(path):
                continue
            name = text(source, node.child_by_field_name("name"))
            if (
                annotations(source, node) & CALLBACKS
                or node.child_by_field_name("body") is None
            ):
                continue
            container = owner(node)
            owner_name = (
                text(source, container.child_by_field_name("name")) if container else ""
            )
            method_tparams = (
                type_parameter_names(source, container) if container else set()
            ) | type_parameter_names(source, node)
            arity, varargs, param_types = method_signature(
                source, node, method_tparams, external_types
            )
            if (name, arity) in OBJECT_METHODS:
                continue
            if name == "main" and re.search(
                r"\bstatic\s+void\s+main\s*\(\s*String", text(source, node)
            ):
                continue
            if (
                container is not None
                and container.type == "record_declaration"
                and arity == 0
                and name in type_index["record_components"].get(owner_name, set())
            ):
                continue
            if is_custom_property_accessor(
                source, node, container, name, arity, type_index
            ):
                continue
            if name in strings:
                continue
            matched = [
                call
                for call in calls[name]
                if call_matches_method(
                    call, owner_name, arity, varargs, param_types, type_index
                )
            ]
            if any(production(call.path) for call in matched):
                continue
            rule = (
                "test-only-production-method" if matched else "unused-production-method"
            )
            sym = symbol(source, node)
            container_key = container.start_byte if container is not None else -1
            if method_counts[(container_key, name)] > 1:
                sym = f"{sym}/{arity}"
            findings.append(Finding(path, node.start_point.row + 1, sym, rule))
            removal_spans[path].append(declaration_span(source, node))

    return findings, removal_spans


def audit_rounds(sources, max_rounds=DEFAULT_MAX_ROUNDS):
    """Run fixpoint audit rounds up to max_rounds, breaking early on convergence."""
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    working = dict(sources)
    parsed = {}
    roots = {}
    original_method_counts = {}

    for path, source in working.items():
        tree = PARSER.parse(source)
        if tree.root_node.has_error:
            raise ValueError(f"{path}: cannot audit invalid Java syntax")
        nodes = list(walk(tree.root_node))
        parsed[path] = (source, nodes)
        roots[path] = tree.root_node
        counts = Counter()
        for node in nodes:
            if node.type == "method_declaration" and production(path):
                container = owner(node)
                container_key = container.start_byte if container is not None else -1
                counts[
                    (container_key, text(source, node.child_by_field_name("name")))
                ] += 1
        original_method_counts[path] = counts

    all_findings = []
    rounds_run = 0
    max_rounds_reached = False
    for round_num in range(1, max_rounds + 1):
        rounds_run = round_num
        round_findings, removal_spans = _audit_single_round(
            roots, parsed, original_method_counts
        )
        if not round_findings:
            break
        all_findings.extend(round_findings)
        if round_num == max_rounds:
            max_rounds_reached = True
            break
        if not any(removal_spans.values()):
            break
        for path, spans in removal_spans.items():
            if not spans:
                continue
            masked = mask_spans(working[path], spans)
            working[path] = masked
            tree = PARSER.parse(masked)
            if tree.root_node.has_error:
                raise ValueError(
                    f"{path}: internal error while masking dead declarations in round {round_num}"
                )
            roots[path] = tree.root_node
            parsed[path] = (masked, list(walk(tree.root_node)))

    return AuditReport(
        sorted(all_findings, key=lambda f: (f.path, f.line, f.rule, f.symbol)),
        rounds_run,
        max_rounds_reached,
    )


def audit(sources, max_rounds=DEFAULT_MAX_ROUNDS):
    """Accept relative paths and bytes so tests and Git snapshots use identical rules."""
    return audit_rounds(sources, max_rounds=max_rounds).findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="read-only full-tree check (default)"
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=DEFAULT_MAX_ROUNDS,
        help=f"maximum fixpoint audit rounds (default: {DEFAULT_MAX_ROUNDS})",
    )
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    sources = {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*.java")
        if "target" not in p.relative_to(root).parts
    }
    try:
        report = audit_rounds(sources, max_rounds=args.max_rounds)
        suffix = " (max rounds reached)" if report.max_rounds_reached else ""
        print(
            f"Audited {len(sources)} Java files in {report.rounds} round(s){suffix}; "
            f"{len(report.findings)} findings."
        )
        for finding in report.findings:
            print(finding)
        return int(bool(report.findings))
    except (ValueError, OSError) as error:
        print(error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
