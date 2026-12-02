import java.time.Duration;
import java.util.concurrent.TimeUnit;
import org.flexlb.igraph.IgraphSidConfiguration;
import org.springframework.core.env.StandardEnvironment;

/** Read one explicitly supplied bucket using packaged production SDK/config. Never builds or publishes a tree. */
public class IgraphReadProbe {
    public static void main(String[] args) throws Exception {
        var env = new StandardEnvironment();
        boolean kv = "KV".equals(env.getProperty("constraint.tree.igraph.table.type", "KKV"));
        if (args.length != 1 || !args[0].matches(kv ? "[A-Za-z0-9_.-]+" : "[0-9]+")
                || (!kv && new java.math.BigInteger(args[0]).compareTo(java.math.BigInteger.valueOf(4000)) >= 0)) {
            throw new IllegalArgumentException("usage: IgraphReadProbe.java <KV primary key or decimal bucket 0..3999>");
        }
        var configuration = new IgraphSidConfiguration();
        long started = System.nanoTime();
        var sdk = configuration.constraintTreeIgraphClient(env);
        try {
            var client = configuration.sidBucketClient(sdk, env);
            var timeout = Duration.ofMillis(Long.parseLong(env.getProperty(
                    "constraint.tree.igraph.query.timeout.ms", "5000")));
            var future = client.readAsync(args[0], 2001, timeout);
            try {
                var rows = future.get(timeout.toMillis(), TimeUnit.MILLISECONDS);
                System.out.println("IGRAPH_READ_PROBE " + (kv ? "key=" : "bucket=") + args[0] + " rows=" + rows.size()
                        + " elapsedMs=" + TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started)
                        + " (read only; no tree publication; completeness NOT verified)");
                if (rows.size() >= 2000) { throw new IllegalStateException("possible server/index truncation"); }
            } finally { future.cancel(true); }
        } finally { sdk.close(); }
    }
}
