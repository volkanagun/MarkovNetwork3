package crf.demo

import crf.distributed.*
import crf.factor.GloveFactor
import crf.model.FactorGraphModel
import crf.tensor.{Backend, StorchParameterTensor}
import crf.train.{LBFGSTrainer, LBFGSTrainerSettings, TrainingLogger}
import nlp.embeddings.{Embedding, EmbeddingFile}
import nlp.util.ConsoleProgress
import org.apache.ignite.compute.JobExecutionContext
import org.bytedeco.javacpp.PointerScope

import java.io.*
import java.lang.management.ManagementFactory
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.time.Duration
import java.util.zip.{GZIPInputStream, GZIPOutputStream}
import org.apache.ignite.network.ClusterNode
import java.util.UUID
import java.util.concurrent.ForkJoinPool
import java.nio.file.{Files, Path}
import scala.collection.mutable
import scala.collection.parallel.CollectionConverters.*
import scala.io.Source

/** Each allowed node trains a set of sentence batches before returning learned embedding rows.
  * Deploy markovnetwork3-distributed:1.0.32 on the selected compute nodes (override with
  * GLOVE_IGNITE_DEPLOYMENT_VERSION). Lost worker state fails the run rather than
  * silently training stale embeddings. A new run always creates a fresh session.
  */
object DemoDistributedGlove {
  private def integer(name: String, default: Int): Int = sys.env.get(name).fold(default)(_.toInt)
  private final case class Patch(rows: Array[Int], tables: Vector[Array[Double]]) extends Serializable
  // Dictionaries and corpus-wide frequencies are restricted to this sentence set.
  // Pair indices refer to words; each word's subword rows are transmitted only once.
  private final case class Content(sentences: Vector[Vector[String]], words: Array[String],
                                   wordRows: Array[Array[Int]], left: Array[Int], right: Array[Int],
                                   counts: Array[Double]) extends Serializable
  private final case class Request(session: String, widths: Vector[Int], rowCount: Int, patch: Patch,
                                   content: Content, iterations: Int, workers: Int,
                                   initialize: Boolean = false, release: Boolean = false) extends Serializable
  private final case class Result(patch: Patch, loss: Double) extends Serializable
  private val empty = Patch(Array.emptyIntArray, Vector.empty)
  private val emptyContent = Content(Vector.empty, Array.empty[String], Array.empty[Array[Int]],
    Array.emptyIntArray, Array.emptyIntArray, Array.emptyDoubleArray)

  private def encode(value: Serializable): Array[Byte] = {
    val bytes = new ByteArrayOutputStream()
    val out = new ObjectOutputStream(new GZIPOutputStream(bytes))
    try out.writeObject(value) finally out.close()
    bytes.toByteArray
  }
  private def decode[A](bytes: Array[Byte]): A = {
    val in = new ObjectInputStream(new GZIPInputStream(new ByteArrayInputStream(bytes))) {
      override protected def resolveClass(description: ObjectStreamClass): Class[?] =
        try Class.forName(description.getName, false, DemoDistributedGlove.getClass.getClassLoader)
        catch { case _: ClassNotFoundException => super.resolveClass(description) }
    }
    try in.readObject().asInstanceOf[A] finally in.close()
  }
  private def run(cluster: IgniteClusterSettings, nodes: Vector[ClusterNode], requests: Vector[Request]): Vector[Result] =
    {
      val payloads = requests.map(encode)
      val results = IgniteDistributedRuntime.runInlineOnNodes(cluster, nodes, payloads, new Train)
      println(s"[GloVe transfer] jobs=${nodes.size} batches=${requests.map(_.content.sentences.size).sum} " +
        s"embeddingRows=${requests.map(_.patch.rows.length).sum} " +
        s"sentBytes=${payloads.map(_.length.toLong).sum} receivedBytes=${results.map(_.length.toLong).sum}")
      results.map(decode[Result])
    }

  private final class Train extends DistributedContextFunction[Array[Byte], Array[Byte]] {
    override def apply(context: JobExecutionContext, bytes: Array[Byte]): Array[Byte] =
      encode(train(decode[Request](bytes), context.ignite().name()))

    private def train(request: Request, node: String): Result = {
      // Ignite can create a new application class loader for each job. A node-local
      // row store survives that boundary; OS page caching keeps repeated reads local.
      val directory = Path.of(System.getProperty("java.io.tmpdir"), "markov-glove", node)
      val file = directory.resolve(UUID.fromString(request.session).toString + ".rows")
      if (request.release) {
        Files.deleteIfExists(file)
        return Result(empty, 0.0)
      }
      if (request.initialize) {
        Files.createDirectories(directory)
        Files.createFile(file)
        val initial = new RandomAccessFile(file.toFile, "rw")
        try {
          initial.writeInt(request.rowCount)
          // A sparse file reserves offsets, without receiving or writing unrelated rows.
          initial.setLength(4L + request.rowCount.toLong * request.widths.sum * 8)
        } finally initial.close()
      }
      require(Files.isRegularFile(file), "Worker lost its embedding session; restart training")
      val store = new RandomAccessFile(file.toFile, "rw")
      try {
        val rowCount = store.readInt()
        require(rowCount == request.rowCount, "Worker vocabulary changed during training")
        val widths = request.widths
        val offsets = widths.scanLeft(4L)((offset, width) => offset + rowCount.toLong * width * 8)
        val content = request.content
        val rows = content.wordRows.iterator.flatten.toSet.toVector.sorted
        require((rows.iterator ++ request.patch.rows.iterator).forall(r => r >= 0 && r < rowCount))
        // Bulk row I/O avoids a file operation for every embedding component.
        for (t <- widths.indices) {
          val buffer = java.nio.ByteBuffer.allocate(widths(t) * 8)
          for ((row, i) <- request.patch.rows.zipWithIndex) {
            buffer.asDoubleBuffer().put(request.patch.tables(t), i * widths(t), widths(t))
            store.seek(offsets(t) + row.toLong * widths(t) * 8)
            store.write(buffer.array())
          }
        }
        val baseline = widths.indices.map { t =>
          val values = new Array[Double](rows.size * widths(t))
          val buffer = java.nio.ByteBuffer.allocate(widths(t) * 8)
          for ((row, i) <- rows.zipWithIndex) {
            store.seek(offsets(t) + row.toLong * widths(t) * 8)
            store.readFully(buffer.array())
            buffer.asDoubleBuffer().get(values, i * widths(t), widths(t))
          }
          values
        }.toVector
        val scope = new PointerScope()
        val pool = new ForkJoinPool(request.workers)
        try {
          val model = new FactorGraphModel
          val parameters = baseline.indices.map { t =>
            val values = baseline(t).toIndexedSeq
            new StorchParameterTensor(Backend.tensorDouble(values, Seq(rows.size, widths(t))))
          }.toVector
          parameters.foreach(model.addParameter)
          val trainer = new LBFGSTrainer(LBFGSTrainerSettings(maxIterations = request.iterations,
            logger = TrainingLogger.Silent))
          val wordRows = content.wordRows.map(_.toVector)
          val records = content.counts.indices.map { i =>
            val count = content.counts(i)
            (content.words(content.left(i)), content.words(content.right(i))) ->
              GloveFactor.IndexedCooccurrence(wordRows(content.left(i)), wordRows(content.right(i)),
                math.log(count), math.pow(math.min(count / 10.0, 1.0), 0.75))
          }.toMap
          var loss = 0.0
          var trainedBatches = 0
          var pairCount = 0
          // One model, optimizer and CPU pool per set. Each batch sees earlier local updates.
          for (batch <- content.sentences) {
            val pairs = Embedding.count(batch, 5).pairs.keysIterator.toVector.sorted.flatMap(records.get)
            if (pairs.nonEmpty) {
              val batchScope = new PointerScope()
              try {
                val example = new GloveFactor.IndexedExample(model, pairs, rows, pool)
                loss = trainer.trainExamples(model, Vector(example)).losses.last
                trainedBatches += 1
                pairCount += pairs.size
              } finally batchScope.close()
            }
          }
          val updated = parameters.map(p => Backend.toDoubleSeq(p.value).toArray)
          // Return only rows whose values actually changed. Node-local values remain the
          // synchronized baseline until the driver sends the merged patch on a later round.
          val changed = rows.indices.filter(i => baseline.indices.exists { t =>
            (0 until widths(t)).exists(d => updated(t)(i * widths(t) + d) !=
              baseline(t)(i * widths(t) + d))
          }).toVector
          println(s"[GloVe local] node=$node batches=$trainedBatches pairs=$pairCount rows=${rows.size} changed=${changed.size} loss=$loss")
          Result(Patch(changed.map(rows).toArray, updated.indices.map(t =>
            changed.flatMap(i => updated(t).slice(i * widths(t), (i + 1) * widths(t))).toArray).toVector), loss)
        } finally { pool.shutdown(); scope.close() }
      } finally store.close()
    }
  }

  def main(args: Array[String]): Unit = {
    relaunchWithNativeRuntime(args)
    require(args.length <= 1, "Usage: DemoDistributedGlove [corpus-file]")
    val corpus = args.headOption.getOrElse("resources/sentences/sentences-tr.txt")
    val file = sys.env.getOrElse("GLOVE_EMBEDDING_FILE", "resources/embeddings/glove.embedding")
    val runFile = Path.of(sys.env.getOrElse("GLOVE_RUN_FILE", file + ".run"))
    val start = sys.env.get("GLOVE_SENTENCE_START").map(_.toInt).getOrElse(
      if (Files.exists(runFile)) Files.readString(runFile).trim.toInt else 0)
    if (!sys.env.contains("GLOVE_EPOCH_CHILD")) {
      var next = start
      var epoch = 0
      while (epoch < 1000) {
        val command = new java.util.ArrayList[String]()
        val javaName = if (System.getProperty("os.name").toLowerCase(java.util.Locale.ROOT).contains("windows"))
          "java.exe" else "java"
        command.add(Path.of(System.getProperty("java.home"), "bin", javaName).toString)
        val arguments = ManagementFactory.getRuntimeMXBean.getInputArguments.iterator()
        while (arguments.hasNext) command.add(arguments.next())
        command.add("-cp")
        command.add(System.getProperty("java.class.path"))
        command.add("crf.demo.DemoDistributedGlove")
        args.foreach(command.add)
        val process = new ProcessBuilder(command).inheritIO()
        process.environment().put("GLOVE_EPOCH_CHILD", "1")
        process.environment().put("GLOVE_EPOCH_NUMBER", (epoch + 1).toString)
        process.environment().put("GLOVE_SENTENCE_START", next.toString)
        val exit = process.start().waitFor()
        require(exit == 0, s"GloVe epoch ${epoch + 1} failed with exit code $exit; checkpoint remains at $next")
        val saved = if (Files.exists(runFile)) Files.readString(runFile).trim.toInt else next
        if (saved == next) return
        next = saved
        epoch += 1
      }
      return
    }
    val limit = 100000
    val batchSize = integer("GLOVE_LOCAL_BATCH_SENTENCES", 128)
    val batchesPerSet = integer("GLOVE_BATCHES_PER_SET", 42)
    val iterations = integer("GLOVE_ITERATIONS", 1)
    val workers = integer("GLOVE_LOCAL_WORKERS", math.max(1, math.min(16, Runtime.getRuntime.availableProcessors())))
    val minimum = sys.env.getOrElse("GLOVE_MIN_PAIR_FREQUENCY", "7.0").toDouble
    require(start >= 0 && limit > 0 && batchSize > 0 && iterations > 0 && workers > 0 && batchesPerSet > 0)
    require(minimum.isFinite && minimum > 0)
    val configuredAddresses = sys.env.getOrElse("GLOVE_IGNITE_ADDRESSES", "10.10.104.131:10800, 10.10.104.63:10800, 10.10.104.51:10800, " +
        "10.10.104.36:10800, 10.10.104.112:10800, 10.10.104.50:10800, 10.10.104.129:10800, 10.10.106.59:10800, 10.10.104.109:10800, 10.10.104.40:10800, " +
        "10.10.104.116:10800, 10.10.104.54:10800, 10.10.104.137:10800, 10.10.104.115:10800, 10.10.106.49:10800, 10.10.104.130:10800, 10.10.104.35:10800, " +
        "10.10.106.65:10800, 10.10.106.54:10800")
      .split(",").toVector.map(_.trim).filter(_.nonEmpty)
    val healthClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(4)).build()
    val workingNodeAddresses = configuredAddresses.par.filter { address =>
      val host = address.takeWhile(_ != ':')
      val request = HttpRequest.newBuilder(URI.create(s"http://$host:10300/management/v1/cluster/state"))
        .timeout(Duration.ofSeconds(3)).GET().build()
      try {
        val response = healthClient.send(request, HttpResponse.BodyHandlers.ofString())
        response.statusCode() == 200 && response.body().contains("\"msNodes\"")
      } catch {
        case _: java.io.IOException | _: InterruptedException => false
      }
    }.toVector

    val addresses = configuredAddresses.filter(workingNodeAddresses.contains)
    require(addresses.nonEmpty, "No configured Ignite node has a ready cluster state")
    println(s"Ready Ignite nodes: ${addresses.mkString(", ")}")
    val cluster = IgniteClusterSettings.client(addresses, clientName = "DemoDistributedGlove",
      deploymentVersion = sys.env.getOrElse("GLOVE_IGNITE_DEPLOYMENT_VERSION", "1.0.32"))
    val progress = new ConsoleProgress(System.out)
    var cleanup: () => Unit = () => ()
    var epochStart = start
    var more = true
    var epoch = 0
    while (more && epoch < 1) {
    epoch += 1
    println(s"[GloVe] epoch=${sys.env.getOrElse("GLOVE_EPOCH_NUMBER", epoch.toString)}/1000 startingSentence=$epochStart")
    val session = UUID.randomUUID().toString
    cleanup = () => ()
    def sentences(source: Source) = source.getLines().drop(epochStart).take(limit).filter(_.trim.nonEmpty)
    try {
      val words = mutable.Map.empty[String, Double]
      val pairs = mutable.Map.empty[(String, String), Double]
      var total = 0L
      val source = Source.fromFile(corpus, "UTF-8")
      progress.start("counting", limit)
      try for (batch <- sentences(source).grouped(64)) {
        val counts = Embedding.count(batch.toVector, 5)
        counts.words.foreach((w, n) => words.update(w, words.getOrElse(w, 0.0) + n))
        counts.pairs.foreach((p, n) => pairs.update(p, pairs.getOrElse(p, 0.0) + n))
        total += batch.size
        progress.update(total)
      } finally source.close()
      progress.finish()
      if (total == 0) {
        more = false
      } else {
      val embedding = EmbeddingFile.loadSelected(file, words.keySet.toSet, pairs.keySet.toSet,
        8, Embedding.SubwordSettings(), progress)
      embedding.updateFrequencies(pairs, words, progress)
      pairs.clear(); words.clear()
      val defaultNodeNames = addresses.iterator.map(_.takeWhile(_ != ':'))
        .map(host => s"ignite-${host.replace('.', '-')}").toSet
      val allowedNodeNames = sys.env.get("GLOVE_IGNITE_WORKER_NAMES")
        .map(_.split(",").iterator.map(_.trim).filter(_.nonEmpty).toSet)
        .getOrElse(defaultNodeNames)
      val nodes = IgniteDistributedRuntime.computeNodes(cluster).filter(node => allowedNodeNames.contains(node.name()))
      require(nodes.nonEmpty, s"No allowed Ignite compute nodes available: ${allowedNodeNames.mkString(", ")}")
      val widths = embedding.tables.map(_.shape(1))
      val tables = embedding.tables.map(t => Backend.toDoubleSeq(t).toArray)
      def patch(rows: Array[Int]): Patch = Patch(rows, tables.indices.map(t =>
        rows.iterator.flatMap(r => tables(t).slice(r * widths(t), (r + 1) * widths(t)).iterator).toArray).toVector)
      val rowCount = embedding.words.size + embedding.subwords.size
      def request(p: Patch = empty, content: Content = emptyContent,
                  init: Boolean = false, release: Boolean = false) =
        Request(session, widths, rowCount, p, content, iterations, workers, init, release)
      cleanup = () => { run(cluster, nodes, nodes.map(_ => request(release = true))); () }
      // Cache validity is tracked by the driver. First contact carries only rows used by
      // that node's set; later sets carry previously unseen or changed active rows.
      val known = nodes.map(_ => mutable.BitSet.empty)
      val initialized = Array.fill(nodes.size)(false)
      val dirty = nodes.map(_ => mutable.BitSet.empty)
      val allChanged = mutable.BitSet.empty
      val trainingSource = Source.fromFile(corpus, "UTF-8")
      var completed = 0L
      progress.start("training", total)
      val sets = sentences(trainingSource).grouped(batchSize).map(_.toVector)
        .grouped(batchesPerSet).map(_.toVector)
      try for (round <- sets.grouped(nodes.size)) {
        val assignments = round.zipWithIndex.flatMap { (batches, node) =>
          val pairs = Embedding.count(batches.flatten, 5).pairs.keysIterator.toVector.sorted
            .filter(p => embedding.frequency(p._1, p._2) >= minimum)
          if (pairs.isEmpty) None else {
            val words = pairs.iterator.flatMap(p => Iterator(p._1, p._2)).toSet.toVector.sorted
            val ids = words.zipWithIndex.toMap
            val content = Content(batches, words.toArray, words.map(w => embedding.rows(w).toArray).toArray,
              pairs.map(p => ids(p._1)).toArray, pairs.map(p => ids(p._2)).toArray,
              pairs.map(p => embedding.frequency(p._1, p._2)).toArray)
            Some((node, content))
          }
        }.toVector
        if (assignments.nonEmpty) {
          val requests = assignments.map { (node, content) =>
            val active = content.wordRows.iterator.flatten.toSet
            val pending = active.iterator.filter(r => !known(node)(r) || dirty(node)(r)).toArray.sorted
            request(patch(pending), content, init = !initialized(node))
          }
          val results = run(cluster, assignments.map(a => nodes(a._1)), requests)
          assignments.zip(requests).foreach { case ((node, _), req) =>
            known(node) ++= req.patch.rows
            dirty(node) --= req.patch.rows
            initialized(node) = true
          }
          // Average final values only across workers that changed a row. Untouched workers
          // do not dilute updates; all workers in a round start from the same driver baseline.
          val sums = mutable.Map.empty[Int, (Int, Vector[Array[Double]])]
          results.foreach { result =>
            result.patch.rows.zipWithIndex.foreach { (row, i) =>
              val (count, values) = sums.getOrElse(row, (0, widths.map(w => new Array[Double](w))))
              for (t <- widths.indices; d <- 0 until widths(t)) values(t)(d) += result.patch.tables(t)(i * widths(t) + d)
              sums.update(row, (count + 1, values))
            }
          }
          sums.foreach { case (row, (count, values)) =>
            for (t <- widths.indices; d <- 0 until widths(t)) tables(t)(row * widths(t) + d) = values(t)(d) / count
          }
          dirty.indices.foreach(i => dirty(i) ++= sums.keysIterator.filter(known(i)))
          allChanged ++= sums.keys
          progress.update(completed, results.map(_.loss).sum / results.size)
        }
        completed += round.iterator.flatMap(_.iterator).map(_.size.toLong).sum
        progress.update(completed)
      } finally trainingSource.close()
      progress.finish()
      if (allChanged.nonEmpty) {
        val rows = allChanged.toArray
        val updated = patch(rows).tables.zip(widths).map { (values, width) =>
          new StorchParameterTensor(Backend.tensorDouble(values.toIndexedSeq, Seq(rows.length, width)))
        }
        embedding.update(rows.toVector, updated)
      }
      EmbeddingFile.saveUpdated(file, embedding, progress)
      epochStart += limit
      Files.writeString(runFile, epochStart.toString)
      more = total == limit
      }
    } finally {
      cleanup()
    }
    }
    try IgniteDistributedRuntime.shutdown(cluster) finally progress.close()
  }

  private def relaunchWithNativeRuntime(args: Array[String]): Unit = {
    val windows = System.getProperty("os.name").toLowerCase(java.util.Locale.ROOT).contains("windows")
    if (!windows || Runtime.version().feature() >= 21) return
    val home = sys.env.get("CRF_NATIVE_JAVA_HOME").map(Path.of(_)).getOrElse(
      Path.of(sys.env.getOrElse("ProgramFiles", "C:\\Program Files"),
        "JetBrains", "IntelliJ IDEA 2026.3", "jbr"))
    val javaExecutable = home.resolve("bin").resolve("java.exe")
    require(Files.isRegularFile(javaExecutable),
      s"PyTorch needs a newer Windows Java runtime. Set CRF_NATIVE_JAVA_HOME to a compatible JDK (missing $javaExecutable)")
    val command = new java.util.ArrayList[String]()
    command.add(javaExecutable.toString)
    val arguments = ManagementFactory.getRuntimeMXBean.getInputArguments.iterator()
    while (arguments.hasNext) {
      val argument = arguments.next()
      if (!argument.startsWith("-agentlib:jdwp") && !argument.startsWith("-Xrunjdwp"))
        command.add(argument)
    }
    command.add("-cp")
    command.add(System.getProperty("java.class.path"))
    command.add("crf.demo.DemoDistributedGlove")
    args.foreach(command.add)
    System.err.println(s"Relaunching DemoDistributedGlove with $javaExecutable for Windows PyTorch")
    val exitCode = new ProcessBuilder(command).inheritIO().start().waitFor()
    System.exit(exitCode)
  }
}
