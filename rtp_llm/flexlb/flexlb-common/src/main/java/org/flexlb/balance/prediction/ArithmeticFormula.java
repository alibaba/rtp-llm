package org.flexlb.balance.prediction;

import org.springframework.util.ConcurrentLruCache;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.flexlb.balance.prediction.ArithmeticFormulaAst.Node;

/**
 * Arithmetic expression engine shared by routing cost and prefill-time formulas.
 * Supports {@code + - * / ^}, {@code sqrt}, {@code log}, {@code exp}, {@code abs},
 * {@code max}, {@code min}, {@code pow}, and named constants via {@code param(name, value)}.
 * Batch-aware callers may additionally enable {@code sum(expression)}.
 */
public final class ArithmeticFormula {

    private static final int FORMULA_CACHE_SIZE = 128;
    // Equal syntax trees share bytecode even when source text or variable names differ.
    private static final ConcurrentLruCache<Node, Compiled> COMPILED_BY_SYNTAX = new ConcurrentLruCache<>(FORMULA_CACHE_SIZE,
            root -> new Compiled(ArithmeticFormulaCompiler.compile(root),
                    ArithmeticFormulaCompiler.compileIncremental(root)));
    private static final ConcurrentLruCache<ParseKey, ArithmeticFormula> PARSED_FORMULAS =
            new ConcurrentLruCache<>(FORMULA_CACHE_SIZE, ArithmeticFormula::new);

    private record ParseKey(String expression, Map<String, Integer> variables,
                            Set<String> aggregateExcludedVariables, boolean allowAggregates) { }
    private record Compiled(Executable full, ArithmeticFormulaCompiler.Incremental incremental) { }

    private final Compiled compiled;
    private final Set<String> referencedVariables;

    private ArithmeticFormula(ParseKey key) {
        var parser = new ArithmeticFormulaParser(key.expression(), key.variables(),
                key.aggregateExcludedVariables(), key.allowAggregates());
        this.compiled = COMPILED_BY_SYNTAX.get(parser.parse());
        this.referencedVariables = parser.referencedVariables();
    }

    /** Parse a scalar expression; batch aggregates are not available. */
    public static ArithmeticFormula parse(String expression, Map<String, Integer> variables) {
        return parse(expression, variables, Set.of(), false);
    }

    /**
     * Parse with explicit variable bindings and aggregate policy.
     * Variables in {@code aggregateExcludedVariables} may only appear outside {@code sum()}.
     *
     * @throws IllegalArgumentException for malformed expressions, unknown names, or invalid variable indices.
     */
    public static ArithmeticFormula parse(String expression, Map<String, Integer> variables,
                                          Set<String> aggregateExcludedVariables, boolean allowAggregates) {
        if (expression == null) {
            throw new IllegalArgumentException("Formula expression is required");
        }
        return PARSED_FORMULAS.get(new ParseKey(expression, Map.copyOf(variables),
                Set.copyOf(aggregateExcludedVariables), allowAggregates));
    }

    /** Includes variables parsed inside a {@code param()} initial value. */
    public boolean referencesVariable(String variable) {
        return referencedVariables.contains(variable);
    }

    /**
     * Retain fractional and non-finite results for the caller's validation boundary.
     * Inputs must remain stable during this call; aggregates may share one traversal.
     */
    public double evaluateAsDouble(double[] vars, List<double[]> itemVars) {
        return compiled.full().evaluate(vars, itemVars);
    }

    /** A fresh, caller-owned accumulator for a nonempty append-only batch; null on compiler fallback. */
    public Aggregation newAggregation() {
        return compiled.incremental() == null ? null : new Aggregation(compiled.incremental());
    }

    public static final class Aggregation {
        private final ArithmeticFormulaCompiler.Incremental program;
        private final double[] sums;
        private boolean nonempty;

        private Aggregation(ArithmeticFormulaCompiler.Incremental program) {
            this.program = program;
            sums = new double[program.aggregateCount()];
        }

        public void append(double[] itemVars) {
            program.append(itemVars, sums);
            nonempty = true;
        }

        public double evaluate(double[] batchVars) {
            if (!nonempty) throw new IllegalStateException("Append an item before evaluating a batch");
            return program.evaluate(batchVars, sums);
        }
    }

    interface Executable {
        double evaluate(double[] vars, List<double[]> items);
    }
}
