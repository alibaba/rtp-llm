import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import java.util.Arrays;

/**
 * Indexes compressed text-prefix nodes and tracks historical matches in arrival order.
 */
class PrefixHistory {
  private static final int INF = Integer.MAX_VALUE;

  public static void main(String[] args) throws Exception {
    var c = map(args[0] + ".chains.bin");
    var rows = map(args[0] + ".rows.bin");
    int chains = Math.toIntExact(c.getLong()), n = Math.toIntExact(rows.getLong());
    rows.getLong();
    String outPath = args[1];
    boolean textOnly = args.length > 2;
    long[] points = new long[1 + chains + n];
    int length = 1;
    for (int i = 0; i < chains; i++) points[length++] = c.getLong(8 + 24 * i + 8);
    int selected = 0;
    for (int i = 0; i < n; i++) {
      int at = 16 + i * 24;
      if (textOnly && rows.getLong(at + 16) >= 0)
        continue;
      points[length++] = rows.getLong(at + 8);
      selected++;
    }
    Arrays.sort(points, 0, length);
    int vertices = 1;
    for (int i = 1; i < length; i++)
      if (points[i] != points[vertices - 1])
        points[vertices++] = points[i];
    int[] parent = new int[vertices], depth = new int[vertices], begin = new int[vertices],
          end = new int[vertices], next = new int[vertices], earliest = new int[vertices],
          count = new int[vertices], terminals = new int[vertices], children = new int[vertices],
          group512 = new int[vertices], group4096 = new int[vertices], block = new int[vertices];
    int chainAt = 8;
    for (int v = 1; v < vertices; v++) {
      while (chainAt + 24 < c.limit() && c.getLong(chainAt + 24) <= points[v]) chainAt += 24;
      long first = c.getLong(chainAt);
      if (points[v] < first || points[v] - first >= c.getLong(chainAt + 16))
        throw new IllegalStateException("Invalid chain");
      int p = points[v - 1] >= first ? v - 1 : point(points, vertices, c.getLong(chainAt + 8));
      parent[v] = p;
      depth[v] = depth[p] + (int) (points[v] - (points[v - 1] >= first ? points[p] : first - 1));
      if (depth[v] <= depth[p] || depth[v] > 1048576)
        throw new IllegalStateException("Invalid depth");
    }
    int[] leaf = new int[selected], ms = new int[selected];
    Arrays.fill(earliest, INF);
    for (int i = 0, j = 0; i < n; i++) {
      int at = 16 + i * 24, image = (int) rows.getLong(at + 16);
      if (textOnly && image >= 0)
        continue;
      int v = point(points, vertices, rows.getLong(at + 8));
      if (image > depth[v])
        throw new IllegalStateException("Invalid image position");
      leaf[j] = v;
      ms[j] = Math.toIntExact(rows.getLong(at));
      earliest[v] = Math.min(earliest[v], j++);
      count[v]++;
      terminals[v]++;
    }
    // Subtree sizes give each prefix a contiguous preorder interval.
    Arrays.fill(end, 1);
    for (int v = vertices - 1; v > 0; v--) {
      int p = parent[v];
      earliest[p] = Math.min(earliest[p], earliest[v]);
      count[p] += count[v];
      if (count[v] > 0)
        children[p]++;
      end[p] += end[v];
    }
    if (count[0] != selected)
      throw new IllegalStateException("Invalid request total");
    for (int v = 0; v < vertices; v++) {
      int p = parent[v], rounded = depth[v] / 512 * 512;
      if (v > 0) {
        if (depth[v] >= 512)
          group512[v] = depth[p] < 512 ? v : group512[p];
        if (depth[v] >= 4096)
          group4096[v] = depth[p] < 4096 ? v : group4096[p];
        begin[v] = next[p];
        next[p] += end[v];
      }
      next[v] = begin[v] + 1;
      end[v] += begin[v];
      if (rounded > 0)
        block[v] = depth[p] >= rounded ? block[p] : v;
    }
    ByteBuffer buffer = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
    try (var f = Files.newOutputStream(Path.of(outPath + ".trees"))) {
      for (int v = 1; v < vertices; v++) {
        if (parent[v] == 0 && count[v] == 1)
          put(f, buffer, 0, 1);
        if (count[v] >= 2 && children[v] + terminals[v] >= 2)
          put(f, buffer, depth[v], count[v]);
      }
      // Empty-text requests have no positive shared text prefix.
      for (int i = 0; i < terminals[0]; i++) put(f, buffer, 0, 1);
      f.write(buffer.array(), 0, buffer.position());
      buffer.clear();
    }
    // Range maxima track the most recent earlier arrival in each prefix subtree.
    int scale = 1;
    while (scale < vertices) scale *= 2;
    int[] latest = new int[scale * 2];
    Arrays.fill(latest, -1);
    int[] percent = {25, 75, 95};
    int[] ages = new int[4];
    try (var f = Files.newOutputStream(Path.of(outPath))) {
      for (int i = 0; i < selected; i++) {
        int v = leaf[i], matched = v;
        while (matched > 0 && earliest[matched] >= i) matched = parent[matched];
        int best = depth[matched] / 512 * 512;
        Arrays.fill(ages, -1);
        int prefix = matched;
        for (int k = 3; k >= 0; k--) {
          int needed = k == 0 ? 512 : ((depth[v] * percent[k - 1] + 51199) / 51200) * 512;
          if (needed == 0 || needed > best)
            continue;
          while (depth[parent[prefix]] >= needed) prefix = parent[prefix];
          int previous = max(latest, begin[prefix], end[prefix], scale);
          if (previous < 0 || previous > ms[i])
            throw new IllegalStateException("Invalid previous request");
          ages[k] = ms[i] - previous;
        }
        int deepestAge = -1;
        if (best > 0) {
          int shared = block[matched];
          deepestAge = ms[i] - max(latest, begin[shared], end[shared], scale);
        }
        put(f, buffer, ms[i], depth[v], best, deepestAge, group512[v], group4096[v]);
        put(f, buffer, ages);
        for (int pos = begin[v] + scale; pos > 0 && latest[pos] != ms[i]; pos /= 2)
          latest[pos] = ms[i];
      }
      f.write(buffer.array(), 0, buffer.position());
    }
  }

  private static ByteBuffer map(String path) throws IOException {
    try (FileChannel file = FileChannel.open(Path.of(path))) {
      return file.map(FileChannel.MapMode.READ_ONLY, 0, file.size()).order(ByteOrder.LITTLE_ENDIAN);
    }
  }

  private static int point(long[] points, int length, long raw) {
    int found = Arrays.binarySearch(points, 0, length, raw);
    if (found < 0)
      throw new IllegalStateException("Missing node " + raw);
    return found;
  }

  private static void put(OutputStream out, ByteBuffer buffer, int... values) throws IOException {
    if (buffer.remaining() < values.length * 4) {
      out.write(buffer.array(), 0, buffer.position());
      buffer.clear();
    }
    for (int v : values) buffer.putInt(v);
  }

  private static int max(int[] values, int x, int y, int scale) {
    int answer = -1;
    for (x += scale, y += scale; x < y; x /= 2, y /= 2) {
      if (x % 2 > 0)
        answer = Math.max(answer, values[x++]);
      if (y % 2 > 0)
        answer = Math.max(answer, values[--y]);
    }
    return answer;
  }
}
