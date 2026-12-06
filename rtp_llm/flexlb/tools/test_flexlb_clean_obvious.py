"""Regression tests for the read-only unused Java source audit."""

import importlib.util
import sys
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "flexlb_clean_obvious", Path(__file__).with_name("flexlb-clean-obvious.py")
)
audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit
spec.loader.exec_module(audit)


class UnusedJavaTest(unittest.TestCase):
    def findings(self, main, test="", other=""):
        sources = {"a/src/main/java/A.java": main.encode()}
        if test:
            sources["a/src/test/java/ATest.java"] = test.encode()
        if other:
            sources["b/src/main/java/B.java"] = other.encode()
        return audit.audit(sources)

    def test_unused_import_and_field(self):
        findings = self.findings(
            "import java.util.List; class A { private int unused; }"
        )
        self.assertEqual(
            {f.rule for f in findings}, {"unused-import", "unused-private-field"}
        )

    def test_import_used_by_annotation_and_javadoc(self):
        self.assertEqual(
            [],
            self.findings(
                "import x.Bean; import java.util.List; /** {@link List} */ @Bean class A {}"
            ),
        )

    def test_test_reference_does_not_keep_production_method(self):
        findings = self.findings(
            "class A { void helper() {} }",
            "class ATest { void run() { new A().helper(); } }",
        )
        self.assertEqual([f.rule for f in findings], ["test-only-production-method"])

    def test_cross_module_reference_keeps_method(self):
        self.assertEqual(
            [],
            self.findings(
                "class A { void helper() {} }",
                other="class B { @Override public void run() { new A().helper(); } }",
            ),
        )

    def test_method_reference_keeps_method(self):
        self.assertEqual(
            [], self.findings("class A { void helper() {} Runnable r = this::helper; }")
        )

    def test_comments_are_not_calls(self):
        self.assertEqual(
            [
                f.rule
                for f in self.findings("class A { /* helper() */ void helper() {} }")
            ],
            ["unused-production-method"],
        )

    def test_recursion_does_not_make_a_dead_method_live(self):
        self.assertEqual(
            [f.rule for f in self.findings("class A { void helper() { helper(); } }")],
            ["unused-production-method"],
        )

    def test_same_named_delegation_is_a_real_call(self):
        self.assertEqual(
            [],
            self.findings(
                "class A { void run() {} }",
                other="class B { @Override public void run() { a.run(); } }",
            ),
        )

    def test_callbacks_and_main_are_not_dead(self):
        self.assertEqual(
            [],
            self.findings(
                """class A {
            @Override public void run() {}
            @org.springframework.context.annotation.Bean Object bean() { return null; }
            @JsonCreator static A from(String value) { return new A(); }
            public static void main(String[] args) {}
        }"""
            ),
        )

    def test_reflection_and_lombok_fields_are_retained(self):
        self.assertEqual(
            [],
            self.findings(
                'class A { private int state; @Override public void run() { reflect("state"); } }'
            ),
        )
        self.assertEqual([], self.findings("@Getter class A { private int state; }"))

    def test_test_fixture_counts_as_test(self):
        findings = audit.audit(
            {
                "a/src/main/java/A.java": b"class A { void helper() {} }",
                "a/src/testFixtures/java/Fixture.java": b"class Fixture { void run() { new A().helper(); } }",
            }
        )
        self.assertEqual([f.rule for f in findings], ["test-only-production-method"])

    def test_unrelated_same_named_method_does_not_hide_dead_method(self):
        findings = self.findings(
            "class A { void helper() {} }",
            other="class B { void helper() {} @Override public void run() { helper(); } }",
        )
        self.assertEqual(
            [("A.helper", "unused-production-method")],
            [(f.symbol, f.rule) for f in findings],
        )

    def test_ambiguous_unresolved_receiver_is_retained_conservatively(self):
        self.assertEqual(
            [],
            self.findings(
                "class A { void helper() {} }",
                other="class B { Object ref; @Override public void run() { ref.helper(); } }",
            ),
        )

    def test_overload_arity_and_argument_types_catch_unused_and_test_only_overloads(
        self,
    ):
        findings = audit.audit(
            {
                "a/src/main/java/pkg/RequestLifecycle.java": b"""
                    package pkg;
                    import java.util.concurrent.CompletableFuture;
                    class RequestContext {}
                    class RequestLifecycle {
                        CompletableFuture<?> register(RequestContext ctx) {
                            return register(ctx, 0, () -> {});
                        }
                        CompletableFuture<?> register(RequestContext ctx, Runnable onReg) {
                            return register(ctx, 0, onReg);
                        }
                        CompletableFuture<?> register(RequestContext ctx, int code, Runnable onReg) {
                            return null;
                        }
                    }
                """,
                "a/src/main/java/pkg/Caller.java": b"""
                    package pkg;
                    import io.ext.Gauge;
                    import io.ext.MeterRegistry;
                    class Monitor { void register(String name, int type) {} }
                    class Caller {
                        RequestLifecycle lifecycle;
                        Monitor monitor;
                        MeterRegistry meterRegistry;
                        @Override public void run() {
                            RequestContext ctx = new RequestContext();
                            lifecycle.register(ctx, 1, () -> {});
                            monitor.register("m", 1);
                            Gauge.builder("m").register(meterRegistry);
                        }
                    }
                """,
                "a/src/test/java/pkg/LifecycleTest.java": b"""
                    package pkg;
                    class LifecycleTest {
                        void test() {
                            RequestLifecycle lifecycle = new RequestLifecycle();
                            lifecycle.register(new RequestContext());
                        }
                    }
                """,
            }
        )
        self.assertEqual(
            [
                ("RequestLifecycle.register/1", "test-only-production-method"),
                ("RequestLifecycle.register/2", "unused-production-method"),
            ],
            [(f.symbol, f.rule) for f in findings],
        )

    def test_polymorphic_interface_and_subclass_calls_are_retained(self):
        self.assertEqual(
            [],
            self.findings(
                """
                interface Service { void work(int n); }
                class Base implements Service {
                    public void work(int n) {}
                    void inherited(long x) {}
                }
                class Sub extends Base {
                    @Override public void run() { inherited(1); }
                }
                """,
                other="class Caller { Service s; @Override public void run() { s.work(42); } }",
            ),
        )

    def test_external_import_name_collision_and_custom_lombok_accessor_are_retained(
        self,
    ):
        self.assertEqual(
            [],
            audit.audit(
                {
                    "a/src/main/java/pkg/LocalType.java": b"""
                        package pkg;
                        class Holder { enum Type { A } }
                    """,
                    "a/src/main/java/pkg/Schema.java": b"""
                        package pkg2;
                        import java.lang.reflect.*;
                        class Schema { static String inspect(Type type) { return ""; } }
                        class Server {
                            @Override public void run() {
                                Class<?> c = String.class;
                                Schema.inspect(c);
                            }
                        }
                    """,
                    "a/src/main/java/pkg/Config.java": b"""
                        package pkg;
                        import lombok.Getter;
                        import lombok.Setter;
                        @Getter @Setter
                        class Config {
                            private boolean enabled;
                            public void setEnabled(boolean enabled) { this.enabled = enabled; }
                        }
                    """,
                }
            ),
        )

    def test_unused_overloads_are_all_reported(self):
        self.assertEqual(
            2, len(self.findings("class A { void helper() {} void helper(int n) {} }"))
        )

    def test_unused_private_constructor_overload_is_reported(self):
        findings = self.findings(
            """
            class A {
                private A(int value) {}
                private A(String value, long id) {}
                static A instance = new A(1);
            }
        """
        )
        self.assertEqual(
            [("A.A/2", "unused-private-constructor")],
            [(f.symbol, f.rule) for f in findings],
        )

    def test_constructor_with_same_name_in_another_file_does_not_hide_finding(self):
        findings = self.findings(
            "class A { private A(int value) {} }",
            other="class B { static class A { A(int x) {} } A instance = new A(1); }",
        )
        self.assertEqual([f.rule for f in findings], ["unused-private-constructor"])

    def test_constructor_delegation_and_varargs_are_retained(self):
        self.assertEqual(
            [],
            self.findings(
                """
            class A {
                private A() { this(1, 2); }
                private A(int... values) {}
                static A instance = new A();
            }
        """
            ),
        )
        self.assertEqual(
            [],
            self.findings(
                """
            class A {
                private A(int x) {}
                static class B extends A { B() { super(1); } }
            }
        """
            ),
        )

    def test_private_constructor_can_prevent_default_construction(self):
        self.assertEqual([], self.findings("class A { private A() {} }"))

    def test_generated_and_indirect_constructor_calls_are_retained(self):
        for source in (
            "@Builder @Jacksonized class A { private A(int value) {} }",
            "class A { @Builder private A(int value) {} }",
            "class A { private A(int value) {} static IntFunction<A> f = A::new; }",
            "class A { private A(int value) {} static Class<?> type = A.class; }",
            'class A { private A(int value) {} static String type = "com.example.A"; }',
        ):
            with self.subTest(source=source):
                self.assertEqual([], self.findings(source))

    def test_invalid_syntax_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "invalid Java syntax"):
            self.findings("class A {")

    def test_audit_does_not_mutate_inputs(self):
        sources = {
            "a/src/main/java/A.java": (
                b"import java.util.ArrayList;\n"
                b"class A { void outer() { inner(); } void inner() { new ArrayList<>(); } }"
            )
        }
        before = sources.copy()
        audit.audit(sources)
        self.assertEqual(before, sources)

    def test_clean_input_breaks_early_after_first_round(self):
        report = audit.audit_rounds(
            {"a/src/main/java/A.java": b"class A { @Override public void run() {} }"}
        )
        self.assertEqual([], report.findings)
        self.assertEqual(1, report.rounds)
        self.assertFalse(report.max_rounds_reached)

    def test_multi_round_cascades_methods_fields_constructors_and_imports(self):
        report = audit.audit_rounds(
            {
                "a/src/main/java/pkg/Response.java": b"""
                    package pkg;
                    import java.util.ArrayList;
                    import java.util.LinkedHashMap;
                    class Response {
                        private final LinkedHashMap<String, String> cache = new LinkedHashMap<>();
                        private Response(int x) {}
                        /** See {@link ArrayList}. */
                        static Response copyOf() {
                            new Response(1).helper();
                            return new Response();
                        }
                        private Response() {}
                        private void helper() {
                            cache.clear();
                            new ArrayList<>();
                        }
                    }
                """,
                "a/src/test/java/pkg/ResponseTest.java": b"""
                    package pkg;
                    class ResponseTest {
                        void test() { Response.copyOf(); }
                    }
                """,
            }
        )
        self.assertEqual(
            [
                ("ArrayList", "unused-import"),
                ("LinkedHashMap", "unused-import"),
                ("Response.cache", "unused-private-field"),
                ("Response.Response/1", "unused-private-constructor"),
                ("Response.copyOf", "test-only-production-method"),
                ("Response.helper", "unused-production-method"),
            ],
            [(f.symbol, f.rule) for f in report.findings],
        )
        self.assertFalse(report.max_rounds_reached)
        self.assertLess(report.rounds, audit.DEFAULT_MAX_ROUNDS)

    def test_multi_declarator_field_masks_dead_declarators_across_rounds(self):
        report = audit.audit_rounds(
            {
                "a/src/main/java/A.java": b"""
                    class A {
                        private int a = 1, b = a + 2, live = 3;
                        @Override public String toString() { return String.valueOf(live); }
                    }
                """
            }
        )
        self.assertEqual(
            [("A.a", "unused-private-field"), ("A.b", "unused-private-field")],
            [(f.symbol, f.rule) for f in report.findings],
        )
        self.assertEqual(3, report.rounds)
        self.assertFalse(report.max_rounds_reached)

    def test_overload_arity_suffix_preserved_across_rounds(self):
        report = audit.audit_rounds(
            {
                "a/src/main/java/A.java": b"""
                    class A {
                        void f(int x) { f(x, 0); }
                        void f(int x, int y) {}
                    }
                """
            }
        )
        self.assertEqual(
            [
                ("A.f/1", "unused-production-method"),
                ("A.f/2", "unused-production-method"),
            ],
            [(f.symbol, f.rule) for f in report.findings],
        )
        self.assertEqual(3, report.rounds)
        self.assertFalse(report.max_rounds_reached)

    def test_max_rounds_caps_deep_chain_and_allows_early_break(self):
        methods = [f"    void m{i}() {{ m{i + 1}(); }}" for i in range(1, 12)]
        methods.append("    void m12() {}")
        source = ("class Chain {\n" + "\n".join(methods) + "\n}\n").encode()
        sources = {"a/src/main/java/Chain.java": source}

        default_report = audit.audit_rounds(sources)
        self.assertEqual(10, audit.DEFAULT_MAX_ROUNDS)
        self.assertEqual(10, default_report.rounds)
        self.assertTrue(default_report.max_rounds_reached)
        self.assertEqual(
            [f"Chain.m{i}" for i in range(1, 11)],
            [f.symbol for f in default_report.findings],
        )

        extended_report = audit.audit_rounds(sources, max_rounds=15)
        self.assertEqual(13, extended_report.rounds)
        self.assertFalse(extended_report.max_rounds_reached)
        self.assertEqual(
            [f"Chain.m{i}" for i in range(1, 13)],
            [f.symbol for f in extended_report.findings],
        )

    def test_invalid_max_rounds_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "max_rounds"):
            audit.audit_rounds({"a/src/main/java/A.java": b"class A {}"}, max_rounds=0)


if __name__ == "__main__":
    unittest.main()
