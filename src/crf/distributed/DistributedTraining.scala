package crf.distributed

import crf.factor.GloveFactor
import crf.inference.{InferenceEngine, LoopyBP, MeanField}
import crf.io.BinaryModelSerializer
import crf.model.FactorGraphModel
import crf.tensor.{Backend, StorchParameterTensor, Tensor}
import crf.train.*
import crf.variable.{DiscreteVar, TensorVar, Variable}

import java.io.Serializable
import java.lang.ref.SoftReference
import java.util.concurrent.{Callable, ConcurrentHashMap, Executors}
import org.apache.ignite.network.ClusterNode
import scala.jdk.CollectionConverters.*
import scala.util.Random

sealed trait DistributedInferenceSettings extends Serializable {
  def createEngine(): InferenceEngine
}

object DistributedInferenceSettings {
  final case class MeanFieldSettings(
                                      maxIterations: Int = 20,
                                      damping: Double = 0.4,
                                      tolerance: Double = 1e-4
                                    ) extends DistributedInferenceSettings {
    override def createEngine(): InferenceEngine =
      new MeanField(maxIterations = maxIterations, damping = damping, tolerance = tolerance)
  }

  final case class LoopyBPSettings(
                                    maxIterations: Int = 10
                                  ) extends DistributedInferenceSettings {
    override def createEngine(): InferenceEngine =
      new LoopyBP(maxIterations = maxIterations)
  }
}

final case class DistributedLBFGSTrainerSettings(
                                                  inference: DistributedInferenceSettings =
                                                    DistributedInferenceSettings.MeanFieldSettings(),
                                                  distributed: DistributedExecutionSettings = DistributedExecutionSettings(),
                                                  maxIterations: Int = 50,
                                                  memorySize: Int = 10,
                                                  initialStepSize: Double = 1.0,
                                                  tolerance: Double = 1e-6,
                                                  batchSize: Int = Int.MaxValue,
                                                  parallelBatchSize: Int = Int.MaxValue,
                                                  batchSeed: Long = 0L,
                                                  logger: TrainingLogger = TrainingLogger.Console,
                                                  evaluationParallelism: Int = 1
                                                ) extends Serializable

final class DistributedLBFGSTrainer(
                                      val settings: DistributedLBFGSTrainerSettings = DistributedLBFGSTrainerSettings()
                                    ) extends Trainer {

  var lastReport: Option[TrainingReport] = None
  private val batchRandom = new Random(settings.batchSeed)

  private final case class LineSearchResult(
                                             stepSize: Double,
                                             attempts: Int,
                                             accepted: Boolean,
                                             evaluation: Option[(Double, Tensor)]
                                           )

  override def train(model: FactorGraphModel, data: Seq[Any]): Unit = {
    val examples = data.map {
      case example: LBFGSExample => example
      case other =>
        throw new IllegalArgumentException(
          s"DistributedLBFGSTrainer expects LBFGSExample, got ${other.getClass.getName}"
        )
    }
    trainExamples(model, examples)
  }

  def trainExamples(model: FactorGraphModel, data: Seq[LBFGSExample]): TrainingReport = {
    require(data.nonEmpty, "DistributedLBFGSTrainer requires at least one training example")

    val serialized = data.map(SerializedLBFGSExample.from)
    val snapshot = ParameterSnapshot.fromModel(model)
    val prepared = IgniteDistributedRuntime.prepare(
      serialized,
      operation = DistributedOperationKind.LossAndGradient,
      settings = settings.distributed,
      expectedRuns = estimatedEvaluationCount(settings.maxIterations),
      broadcastBytesPerRun = snapshot.estimatedBytes
    )

    if (prepared.executionMode == DistributedExecutionMode.Local) {
      prepared.close()
      val localTrainer = new LBFGSTrainer(
        inferenceFactory = () => settings.inference.createEngine(),
        maxIterations = settings.maxIterations,
        memorySize = settings.memorySize,
        initialStepSize = settings.initialStepSize,
        tolerance = settings.tolerance,
        batchSize = settings.batchSize,
        batchSeed = settings.batchSeed,
        logger = settings.logger
      )
      val report = localTrainer.trainExamples(model, data)
      lastReport = Some(report)
      report
    } else {
      try trainPrepared(model, prepared)
      finally prepared.close()
    }
  }

  def trainPrepared(
                     model: FactorGraphModel,
                     workload: PreparedWorkload[SerializedLBFGSExample],
                     gloveRows: Vector[Int] = Vector.empty
                   ): TrainingReport = {
    require(workload.summary.itemCount > 0, "DistributedLBFGSTrainer requires at least one prepared example")
    require(settings.batchSize > 0, s"DistributedLBFGSTrainer requires batchSize > 0, got ${settings.batchSize}")
    require(settings.evaluationParallelism > 0, "DistributedLBFGSTrainer requires positive evaluation parallelism")
    require(
      settings.parallelBatchSize > 0,
      s"DistributedLBFGSTrainer requires parallelBatchSize > 0, got ${settings.parallelBatchSize}"
    )

    val parameters = TrainerSupport.parameterSeq(model)
    val parameterCount = model.parameters.map(_.value.shape.product.toLong).sum
    val losses = scala.collection.mutable.ArrayBuffer.empty[Double]
    val history = scala.collection.mutable.ArrayBuffer.empty[(Tensor, Tensor, Double)]
    val trainingStart = System.nanoTime()
    val effectiveBatchSize = math.min(settings.parallelBatchSize, workload.summary.itemCount)
    val shardBatchSize = math.min(settings.batchSize, effectiveBatchSize)
    val computeNodes =
      if (workload.executionMode == DistributedExecutionMode.Ignite &&
        (gloveRows.nonEmpty || settings.evaluationParallelism > 1))
        IgniteDistributedRuntime.computeNodes(workload.settings.cluster)
      else Vector.empty[ClusterNode]

    logProgress(
      phase = "start",
      details =
        f"samples=${workload.summary.itemCount}%d params=$parameterCount%d driver_backend=${Backend.deviceName} " +
          f"max_iterations=${settings.maxIterations}%d parallel_batch_size=$effectiveBatchSize%d shard_batch_size=$shardBatchSize%d " +
          s"evaluation_parallelism=${settings.evaluationParallelism} " +
          s"balanced_nodes=${computeNodes.size} " +
          f"mode=${workload.executionMode} status=initial_evaluation"
    )

    var currentBatch = selectBatch(workload, effectiveBatchSize)
    var x = TrainerSupport.flattenParameters(parameters)
    var (loss, grad) = evaluate(currentBatch, parameters, computeNodes, gloveRows, backward = true)
    losses += loss

    logProgress(
      phase = "init",
      details =
        f"samples=${workload.summary.itemCount}%d batch_size=${batchSizeOf(currentBatch)}%d params=$parameterCount%d driver_backend=${Backend.deviceName} " +
          f"initial_loss=$loss%.6f grad_norm=${TrainerSupport.vectorNorm(grad)}%.6f mode=${workload.executionMode}"
    )

    var iteration = 0
    while (iteration < settings.maxIterations && TrainerSupport.vectorNorm(grad) > settings.tolerance) {
      val iterationStart = System.nanoTime()
      val candidateDirection = Backend.neg(TrainerSupport.twoLoopRecursion(grad, history.toSeq))
      val direction =
        if (TrainerSupport.dot(grad, candidateDirection) < 0.0) candidateDirection
        else Backend.neg(grad)

      val lineSearch = backtrackingLineSearch(parameters, x, loss, grad, direction, computeNodes.nonEmpty) { backward =>
        evaluate(currentBatch, parameters, computeNodes, gloveRows, backward)
      }
      val xNew = Backend.add(x, Backend.mulScalar(direction, lineSearch.stepSize))
      TrainerSupport.assignParameters(parameters, xNew)

      val (lossNew, gradNew) =
        lineSearch.evaluation.getOrElse(evaluate(currentBatch, parameters, computeNodes, gloveRows, backward = true))
      losses += lossNew

      val s = Backend.sub(xNew, x)
      val y = Backend.sub(gradNew, grad)
      val curvature = TrainerSupport.dot(s, y)

      if (curvature > 1e-10) {
        history += ((s, y, 1.0 / curvature))
        if (history.size > settings.memorySize) history.remove(0)
      }

      x = xNew
      loss = lossNew
      grad = gradNew
      iteration += 1

      logProgress(
        phase = s"iter=$iteration",
        details =
          f"samples=${workload.summary.itemCount}%d batch_size=${batchSizeOf(currentBatch)}%d loss=$loss%.6f " +
            f"grad_norm=${TrainerSupport.vectorNorm(grad)}%.6f step=${lineSearch.stepSize}%.6f " +
            f"line_search_attempts=${lineSearch.attempts}%d accepted=${lineSearch.accepted} " +
            s"elapsed=" + TrainerSupport.formatDurationMillis(System.nanoTime() - iterationStart)
      )

      currentBatch = selectBatch(workload, effectiveBatchSize)
    }

    val report = TrainingReport(losses.toSeq, Backend.deviceName)
    lastReport = Some(report)
    logProgress(
      phase = "done",
      details =
        f"samples=${workload.summary.itemCount}%d evals=${losses.size}%d final_loss=${losses.last}%.6f " +
          s"elapsed=" + TrainerSupport.formatDurationMillis(System.nanoTime() - trainingStart)
    )
    report
  }

  private def evaluate(
                        workload: PreparedWorkload[SerializedLBFGSExample],
                        parameters: Seq[StorchParameterTensor],
                        computeNodes: Vector[ClusterNode],
                        gloveRows: Vector[Int],
                        backward: Boolean
                      ): (Double, Tensor) = {
    if (gloveRows.nonEmpty) {
      if (workload.executionMode == DistributedExecutionMode.Local) {
        parameters.foreach(_.zeroGrad())
        val loss = SerializedLBFGSExample.gloveLoss(workload.localItems, parameters, gloveRows)
        if (backward) Backend.backward(loss)
        return (Backend.itemDouble(loss), TrainerSupport.flattenGradients(parameters))
      }
      require(computeNodes.nonEmpty, "GloVe training requires at least one Ignite compute node")
      val keys = workload.keys
      val shardCount = math.min(keys.size, computeNodes.size * settings.evaluationParallelism)
      if (workload.localItems.nonEmpty) {
        val shards = Vector.tabulate(shardCount) { index =>
          val from = (index.toLong * keys.size / shardCount).toInt
          val until = ((index.toLong + 1) * keys.size / shardCount).toInt
          workload.localItems.slice(from, until)
        }
        val operation = EvaluateGloveRecords(ParameterSnapshot.fromParameters(parameters), gloveRows)
        val results = IgniteDistributedRuntime.runInlineOnNodes(workload.settings.cluster, computeNodes, shards, operation)
        results.groupBy(_.workerBackend).foreach { case (backend, evaluations) =>
          logProgress("compute", s"worker=$backend shards=${evaluations.size} transport=inline")
        }
        return (weightedAverageLoss(results), weightedAverageGradients(results).toTensor)
      }
      val table = workload.resourceName.get
      val id = workload.workloadId.get
      val shards = Vector.tabulate(shardCount) { index =>
        val from = (index.toLong * keys.size / shardCount).toInt
        val until = ((index.toLong + 1) * keys.size / shardCount).toInt
        SerializedLBFGSBatchRef(table, id, keys.slice(from, until))
      }
      val operation = EvaluateGloveShard(ParameterSnapshot.fromParameters(parameters), gloveRows)
      val results = IgniteDistributedRuntime.runInlineOnNodes(workload.settings.cluster, computeNodes, shards, operation)
      return (weightedAverageLoss(results), weightedAverageGradients(results).toTensor)
    }

    val snapshot = ParameterSnapshot.fromParameters(parameters)
    val shardSize = math.max(1, math.min(settings.batchSize, batchSizeOf(workload)))

    if (workload.executionMode == DistributedExecutionMode.Ignite &&
      (batchSizeOf(workload) > shardSize || settings.evaluationParallelism > 1)) {
      return evaluateIgniteShards(workload, snapshot, shardSize, computeNodes, backward)
    }

    if (backward) {
      val results = evaluateItems(
        workload,
        EvaluateWithGradientOperation(snapshot, settings.inference)
      )
      val averageLoss = results.map(_.loss).sum / results.size.toDouble
      val avgGradient = averageGradients(results.map(_.gradient))
      (averageLoss, avgGradient.toTensor)
    } else {
      val results = evaluateItems(
        workload,
        EvaluateLossOnlyOperation(snapshot, settings.inference)
      )
      val averageLoss = results.map(_.loss).sum / results.size.toDouble
      val shape = Seq(snapshot.flatParameterLength)
      (averageLoss, Backend.zeros(shape))
    }
  }

  private def evaluateItems[R <: Serializable](
                                                workload: PreparedWorkload[SerializedLBFGSExample],
                                                operation: DistributedFunction[SerializedLBFGSExample, R]
                                              ): Vector[R] =
    workload.executionMode match {
      case DistributedExecutionMode.Local =>
        SerializedLBFGSExample.evaluateInParallel(workload.localItems, settings.evaluationParallelism)(operation.apply)
      case DistributedExecutionMode.Ignite =>
        IgniteDistributedRuntime.run(workload, operation).results
    }

  private def evaluateIgniteShards(
                                    workload: PreparedWorkload[SerializedLBFGSExample],
                                    snapshot: ParameterSnapshot,
                                    shardSize: Int,
                                    computeNodes: Vector[ClusterNode],
                                    backward: Boolean
                                  ): (Double, Tensor) = {
    val tableName = workload.resourceName.getOrElse(
      throw new IllegalStateException("Ignite workload is missing its table name")
    )
    val currentWorkloadId = workload.workloadId.getOrElse(
      throw new IllegalStateException("Ignite workload is missing its workload id")
    )
    val keysByShard = if (computeNodes.size <= 1) workload.keys.grouped(shardSize).toVector
    else {
      val size = workload.keys.size
      val shardCount = math.max(1 + (size - 1) / shardSize, math.min(size, computeNodes.size))
      Vector.tabulate(shardCount) { index =>
        val from = index.toLong * size / shardCount
        val until = (index.toLong + 1) * size / shardCount
        workload.keys.slice(from.toInt, until.toInt)
      }
    }
    val shardRefs = keysByShard.map { keys =>
      SerializedLBFGSBatchRef(tableName, currentWorkloadId, keys)
    }

    def runShards[R <: Serializable](operation: DistributedContextFunction[SerializedLBFGSBatchRef, R]): Vector[R] =
      if (computeNodes.nonEmpty)
        IgniteDistributedRuntime.runInlineOnNodes(workload.settings.cluster, computeNodes, shardRefs, operation)
      else {
        val shardWorkload = IgniteDistributedRuntime.prepareIgniteStreaming(
          shardRefs.iterator,
          settings = workload.settings,
          expectedRuns = 1,
          broadcastBytesPerRun = snapshot.estimatedBytes,
          decisionReason = s"chunked Ignite evaluation: ${shardRefs.size} shards x up to $shardSize examples"
        )
        try IgniteDistributedRuntime.run(shardWorkload, operation).results
        finally shardWorkload.close()
      }

    if (backward) {
      val results = runShards(EvaluateBatchWithGradientOperation(snapshot, settings.inference, settings.evaluationParallelism))
      (weightedAverageLoss(results), weightedAverageGradients(results).toTensor)
    } else {
      val results = runShards(EvaluateBatchLossOnlyOperation(snapshot, settings.inference, settings.evaluationParallelism))
      (weightedAverageLoss(results), Backend.zeros(Seq(snapshot.flatParameterLength)))
    }
  }

  private def backtrackingLineSearch(
                                      parameters: Seq[StorchParameterTensor],
                                      x: Tensor,
                                      loss: Double,
                                      grad: Tensor,
                                      direction: Tensor,
                                      evaluateGradient: Boolean
                                    )(evaluateCandidate: Boolean => (Double, Tensor)): LineSearchResult = {
    val slope = TrainerSupport.dot(grad, direction)
    var step = settings.initialStepSize
    var accepted = false
    var attempts = 0
    var evaluation = Option.empty[(Double, Tensor)]

    while (!accepted && attempts < 20) {
      TrainerSupport.assignParameters(parameters, Backend.add(x, Backend.mulScalar(direction, step)))
      val candidate = evaluateCandidate(evaluateGradient)

      if (candidate._1 <= loss + 1e-4 * step * slope) {
        accepted = true
        if (evaluateGradient) evaluation = Some(candidate)
      } else {
        step *= 0.5
        attempts += 1
      }
    }

    if (!accepted) {
      TrainerSupport.assignParameters(parameters, x)
      LineSearchResult(1e-3, attempts, accepted = false, evaluation = None)
    } else LineSearchResult(step, attempts + 1, accepted = true, evaluation)
  }

  private def selectBatch(
                           workload: PreparedWorkload[SerializedLBFGSExample],
                           effectiveBatchSize: Int
                         ): PreparedWorkload[SerializedLBFGSExample] =
    if (effectiveBatchSize >= workload.summary.itemCount) workload
    else {
      workload.executionMode match {
        case DistributedExecutionMode.Local =>
          val subset = batchRandom.shuffle(workload.localItems).take(effectiveBatchSize)
          new PreparedWorkload[SerializedLBFGSExample](
            executionMode = DistributedExecutionMode.Local,
            summary = workload.summary.copy(itemCount = subset.size),
            decisionReason = workload.decisionReason,
            settings = workload.settings,
            localItems = subset.toVector,
            resourceName = None,
            workloadId = None,
            keys = Vector.empty
          )

        case DistributedExecutionMode.Ignite =>
          val subsetKeys = batchRandom.shuffle(workload.keys).take(effectiveBatchSize)
          new PreparedWorkload[SerializedLBFGSExample](
            executionMode = DistributedExecutionMode.Ignite,
            summary = workload.summary.copy(itemCount = subsetKeys.size),
            decisionReason = workload.decisionReason,
            settings = workload.settings,
            localItems = if (workload.localItems.nonEmpty)
              subsetKeys.map(key => workload.localItems(workload.keys.indexOf(key))).toVector else Vector.empty,
            resourceName = workload.resourceName,
            workloadId = workload.workloadId,
            keys = subsetKeys.toVector
          )
      }
    }

  private def batchSizeOf(workload: PreparedWorkload[SerializedLBFGSExample]): Int =
    workload.executionMode match {
      case DistributedExecutionMode.Local  => workload.localItems.size
      case DistributedExecutionMode.Ignite => workload.keys.size
    }

  private def averageGradients(gradients: Seq[TensorSnapshot]): TensorSnapshot = {
    val first = gradients.headOption.getOrElse(
      throw new IllegalArgumentException("Cannot average an empty gradient sequence")
    )
    val accumulator = Array.fill(first.values.length)(0.0)

    gradients.foreach { gradient =>
      require(
        gradient.values.length == accumulator.length,
        s"Gradient length mismatch, expected ${accumulator.length}, got ${gradient.values.length}"
      )
      var index = 0
      while (index < accumulator.length) {
        accumulator(index) += gradient.values(index)
        index += 1
      }
    }

    val scale = 1.0 / gradients.size.toDouble
    var index = 0
    while (index < accumulator.length) {
      accumulator(index) *= scale
      index += 1
    }

    TensorSnapshot(first.shape, accumulator.toIndexedSeq)
  }

  private def weightedAverageLoss(results: Seq[SerializedBatchLossEvaluation]): Double = {
    val totalCount = results.map(_.count).sum
    require(totalCount > 0, "Cannot average an empty loss sequence")
    results.map(result => result.loss * result.count.toDouble).sum / totalCount.toDouble
  }

  private def weightedAverageGradients(results: Seq[SerializedBatchGradientEvaluation]): TensorSnapshot = {
    val first = results.headOption.getOrElse(
      throw new IllegalArgumentException("Cannot average an empty gradient sequence")
    )
    val accumulator = Array.fill(first.gradient.values.length)(0.0)
    var totalCount = 0

    results.foreach { result =>
      require(
        result.gradient.values.length == accumulator.length,
        s"Gradient length mismatch, expected ${accumulator.length}, got ${result.gradient.values.length}"
      )
      var index = 0
      while (index < accumulator.length) {
        accumulator(index) += result.gradient.values(index) * result.count.toDouble
        index += 1
      }
      totalCount += result.count
    }

    require(totalCount > 0, "Cannot average an empty gradient sequence")
    var index = 0
    while (index < accumulator.length) {
      accumulator(index) /= totalCount.toDouble
      index += 1
    }

    TensorSnapshot(first.gradient.shape, accumulator.toIndexedSeq)
  }

  private def estimatedEvaluationCount(maxIterations: Int): Int =
    2 + (maxIterations * 6)

  private def logProgress(phase: String, details: String): Unit =
    settings.logger.log(s"[${getClass.getSimpleName}] $phase $details")
}

final case class TensorSnapshot(
                                 shape: Seq[Int],
                                 values: IndexedSeq[Double]
                               ) extends Serializable {
  def toTensor: Tensor =
    Backend.tensorDouble(values, shape)

  def estimatedBytes: Long =
    16L + shape.size.toLong * 4L + values.size.toLong * 8L
}

object TensorSnapshot {
  def fromTensor(tensor: Tensor): TensorSnapshot =
    TensorSnapshot(tensor.shape, Backend.toDoubleSeq(tensor).toIndexedSeq)
}

final case class ParameterSnapshot(
                                     parameters: Vector[TensorSnapshot]
                                   ) extends Serializable {
  val flatParameterLength: Int =
    parameters.map(_.values.length).sum

  val estimatedBytes: Long =
    parameters.map(_.estimatedBytes).sum
}

object ParameterSnapshot {
  def fromModel(model: FactorGraphModel): ParameterSnapshot =
    fromParameters(TrainerSupport.parameterSeq(model))

  def fromParameters(parameters: Seq[StorchParameterTensor]): ParameterSnapshot =
    ParameterSnapshot(parameters.map(parameter => TensorSnapshot.fromTensor(parameter.value)).toVector)
}

sealed trait SerializedLBFGSExample extends Serializable

sealed trait SerializedModelExample extends SerializedLBFGSExample {
  def modelBytes: Array[Byte]
}

final case class SerializedDiscreteTargetsExample(
                                                   modelBytes: Array[Byte],
                                                   discreteTargets: Map[Long, Int]
                                                 ) extends SerializedModelExample

final case class SerializedNeuralTargetsExample(
                                                 modelBytes: Array[Byte],
                                                 discreteTargets: Map[Long, Int],
                                                 tensorTargets: Map[Long, TensorSnapshot]
                                               ) extends SerializedModelExample

private[crf] final case class SerializedGloveExample(cooccurrence: GloveFactor.IndexedCooccurrence)
  extends SerializedLBFGSExample

final case class SerializedLossEvaluation(loss: Double) extends Serializable

final case class SerializedGradientEvaluation(
                                               loss: Double,
                                               gradient: TensorSnapshot
                                             ) extends Serializable

final case class SerializedLBFGSBatchRef(
                                          qualifiedTableName: String,
                                          workloadId: String,
                                          itemKeys: Vector[Long]
                                        ) extends Serializable

sealed trait SerializedBatchLossEvaluation extends Serializable {
  def count: Int
  def loss: Double
}

final case class SerializedBatchGradientEvaluation(
                                                    count: Int,
                                                    loss: Double,
                                                    gradient: TensorSnapshot,
                                                    workerBackend: String = ""
                                                  ) extends SerializedBatchLossEvaluation

final case class SerializedBatchLossOnlyEvaluation(
                                                    count: Int,
                                                    loss: Double
                                                  ) extends SerializedBatchLossEvaluation

private final case class EvaluateGloveShard(snapshot: ParameterSnapshot, rows: Vector[Int])
  extends DistributedContextFunction[SerializedLBFGSBatchRef, SerializedBatchGradientEvaluation] {
  override def apply(context: org.apache.ignite.compute.JobExecutionContext, batch: SerializedLBFGSBatchRef): SerializedBatchGradientEvaluation =
    SerializedLBFGSExample.evaluateGloveShard(context, batch, snapshot, rows)
}

/** Batch records travel with the compute request, without transactional table reads. */
private final case class EvaluateGloveRecords(snapshot: ParameterSnapshot, rows: Vector[Int])
  extends DistributedContextFunction[Vector[SerializedLBFGSExample], SerializedBatchGradientEvaluation] {
  override def apply(context: org.apache.ignite.compute.JobExecutionContext,
                     records: Vector[SerializedLBFGSExample]): SerializedBatchGradientEvaluation = {
    val parameters = snapshot.parameters.map(value => new StorchParameterTensor(value.toTensor))
    val loss = SerializedLBFGSExample.gloveLoss(records, parameters, rows)
    Backend.backward(loss)
    println(s"[GloVe compute] node=${context.ignite().name()} records=${records.size} backend=${Backend.deviceName}")
    SerializedBatchGradientEvaluation(records.size, Backend.itemDouble(loss),
      TensorSnapshot.fromTensor(TrainerSupport.flattenGradients(parameters)),
      s"${context.ignite().name()}:${Backend.deviceName}")
  }
}

private final case class EvaluateWithGradientOperation(
                                                        snapshot: ParameterSnapshot,
                                                        inference: DistributedInferenceSettings
                                                      ) extends DistributedFunction[SerializedLBFGSExample, SerializedGradientEvaluation] {
  override def apply(value: SerializedLBFGSExample): SerializedGradientEvaluation =
    SerializedLBFGSExample.evaluateWithGradient(value, snapshot, inference)
}

private final case class EvaluateLossOnlyOperation(
                                                    snapshot: ParameterSnapshot,
                                                    inference: DistributedInferenceSettings
                                                  ) extends DistributedFunction[SerializedLBFGSExample, SerializedLossEvaluation] {
  override def apply(value: SerializedLBFGSExample): SerializedLossEvaluation =
    SerializedLBFGSExample.evaluateLossOnly(value, snapshot, inference)
}

private final case class EvaluateBatchWithGradientOperation(
                                                             snapshot: ParameterSnapshot,
                                                             inference: DistributedInferenceSettings,
                                                             parallelism: Int
                                                           ) extends DistributedContextFunction[
  SerializedLBFGSBatchRef,
  SerializedBatchGradientEvaluation
] {
  override def apply(context: org.apache.ignite.compute.JobExecutionContext, value: SerializedLBFGSBatchRef): SerializedBatchGradientEvaluation =
    SerializedLBFGSExample.evaluateBatchWithGradient(context, value, snapshot, inference, parallelism)
}

private final case class EvaluateBatchLossOnlyOperation(
                                                         snapshot: ParameterSnapshot,
                                                         inference: DistributedInferenceSettings,
                                                         parallelism: Int
                                                       ) extends DistributedContextFunction[
  SerializedLBFGSBatchRef,
  SerializedBatchLossOnlyEvaluation
] {
  override def apply(context: org.apache.ignite.compute.JobExecutionContext, value: SerializedLBFGSBatchRef): SerializedBatchLossOnlyEvaluation =
    SerializedLBFGSExample.evaluateBatchLossOnly(context, value, snapshot, inference, parallelism)
}

object SerializedLBFGSExample {
  private final case class CachedWorkload(tableName: String, id: String) {
    val shards = new ConcurrentHashMap[Vector[Long], SoftReference[Vector[SerializedLBFGSExample]]]()
  }

  private var cachedWorkload: Option[CachedWorkload] = None
  private val cachedGloveLoss = new ConcurrentHashMap[
    (SerializedLBFGSBatchRef, Vector[Int]), SoftReference[GloveFactor.IndexedLoss]]()

  private[distributed] def gloveLoss(
                                      examples: Vector[SerializedLBFGSExample],
                                      parameters: Seq[StorchParameterTensor],
                                      rows: Vector[Int]
                                    ): Tensor =
    compileGloveLoss(examples, rows)(parameters)

  private def compileGloveLoss(
                                examples: Vector[SerializedLBFGSExample],
                                rows: Vector[Int]
                              ): GloveFactor.IndexedLoss =
    GloveFactor.compileIndexedLoss(examples.map {
      case SerializedGloveExample(cooccurrence) => cooccurrence
      case other => throw new IllegalArgumentException(s"Expected a GloVe example, got ${other.getClass.getName}")
    }, rows)

  private[distributed] def evaluateGloveShard(
                                               context: org.apache.ignite.compute.JobExecutionContext,
                                               batch: SerializedLBFGSBatchRef,
                                               snapshot: ParameterSnapshot,
                                               rows: Vector[Int]
                                             ): SerializedBatchGradientEvaluation = {
    val parameters = snapshot.parameters.map(value => new StorchParameterTensor(value.toTensor))
    val cacheKey = (batch, rows)
    val indexedLoss = Option(cachedGloveLoss.get(cacheKey)).flatMap(ref => Option(ref.get())).getOrElse {
      // Fetch and compile independently: other shards must not wait on network I/O under a shared lock.
      val compiled = compileGloveLoss(fetchExamples(context, batch), rows)
      if (cachedGloveLoss.size() >= 128) cachedGloveLoss.clear()
      cachedGloveLoss.put(cacheKey, new SoftReference(compiled))
      compiled
    }
    val loss = indexedLoss(parameters)
    Backend.backward(loss)
    SerializedBatchGradientEvaluation(
      batch.itemKeys.size, Backend.itemDouble(loss), TensorSnapshot.fromTensor(TrainerSupport.flattenGradients(parameters))
    )
  }

  private[distributed] def evaluateInParallel[A, B](items: Vector[A], parallelism: Int)(evaluate: A => B): Vector[B] = {
    val threads = math.min(items.size, math.min(parallelism, Runtime.getRuntime.availableProcessors()))
    if (threads <= 1) items.map(evaluate)
    else {
      val executor = Executors.newFixedThreadPool(threads)
      try {
        val tasks = items.map(item => new Callable[B] {
          override def call(): B = evaluate(item)
        })
        executor.invokeAll(tasks.asJava).asScala.iterator.map(_.get()).toVector
      } finally executor.shutdownNow()
    }
  }

  def from(example: LBFGSExample): SerializedLBFGSExample =
    example match {
      case discrete: SupervisedMeanFieldExample =>
        SerializedDiscreteTargetsExample(
          BinaryModelSerializer.saveToBytes(discrete.model),
          discrete.discreteTargets.view.map { case (variable, target) => variable.id -> target }.toMap
        )

      case discrete: SupervisedBPExample =>
        SerializedDiscreteTargetsExample(
          BinaryModelSerializer.saveToBytes(discrete.model),
          discrete.discreteTargets.view.map { case (variable, target) => variable.id -> target }.toMap
        )

      case discrete: SupervisedInferenceExample =>
        SerializedDiscreteTargetsExample(
          BinaryModelSerializer.saveToBytes(discrete.model),
          discrete.discreteTargets.view.map { case (variable, target) => variable.id -> target }.toMap
        )

      case neural: SupervisedNeuralExample =>
        SerializedNeuralTargetsExample(
          BinaryModelSerializer.saveToBytes(neural.model),
          neural.discreteTargets.view.map { case (variable, target) => variable.id -> target }.toMap,
          neural.tensorTargets.view.map { case (variable, target) => variable.id -> TensorSnapshot.fromTensor(target) }.toMap
        )

      case other =>
        throw new IllegalArgumentException(
          s"Distributed training does not support ${other.getClass.getName}"
        )
    }

  def evaluateWithGradient(
                            example: SerializedLBFGSExample,
                            snapshot: ParameterSnapshot,
                            inference: DistributedInferenceSettings
                          ): SerializedGradientEvaluation = {
    val record = requireModelExample(example)
    val model = restoreModel(record, snapshot)
    val parameters = TrainerSupport.parameterSeq(model)
    parameters.foreach(_.zeroGrad())
    val loss = restoreExample(record, model).loss(() => inference.createEngine())
    Backend.backward(loss)
    SerializedGradientEvaluation(
      loss = Backend.itemDouble(loss),
      gradient = TensorSnapshot.fromTensor(TrainerSupport.flattenGradients(parameters))
    )
  }

  def evaluateLossOnly(
                        example: SerializedLBFGSExample,
                        snapshot: ParameterSnapshot,
                        inference: DistributedInferenceSettings
                      ): SerializedLossEvaluation = {
    val record = requireModelExample(example)
    val model = restoreModel(record, snapshot)
    val loss = restoreExample(record, model).loss(() => inference.createEngine())
    SerializedLossEvaluation(Backend.itemDouble(loss))
  }

  def evaluateBatchWithGradient(
                                 context: org.apache.ignite.compute.JobExecutionContext,
                                 batch: SerializedLBFGSBatchRef,
                                 snapshot: ParameterSnapshot,
                                 inference: DistributedInferenceSettings,
                                 parallelism: Int = 1
                               ): SerializedBatchGradientEvaluation = {
    require(batch.itemKeys.nonEmpty, "Cannot evaluate an empty distributed training batch")
    val evaluations = evaluateInParallel(shardExamples(context, batch, parallelism), parallelism) { example =>
      evaluateWithGradient(example, snapshot, inference)
    }

    SerializedBatchGradientEvaluation(
      count = evaluations.size,
      loss = evaluations.map(_.loss).sum / evaluations.size.toDouble,
      gradient = averageGradientSnapshots(evaluations.map(_.gradient))
    )
  }

  def evaluateBatchLossOnly(
                             context: org.apache.ignite.compute.JobExecutionContext,
                             batch: SerializedLBFGSBatchRef,
                             snapshot: ParameterSnapshot,
                             inference: DistributedInferenceSettings,
                             parallelism: Int = 1
                           ): SerializedBatchLossOnlyEvaluation = {
    require(batch.itemKeys.nonEmpty, "Cannot evaluate an empty distributed training batch")
    val losses = evaluateInParallel(shardExamples(context, batch, parallelism), parallelism) { example =>
      evaluateLossOnly(example, snapshot, inference).loss
    }

    SerializedBatchLossOnlyEvaluation(
      count = losses.size,
      loss = losses.sum / losses.size.toDouble
    )
  }

  private def requireModelExample(example: SerializedLBFGSExample): SerializedModelExample =
    example match {
      case record: SerializedModelExample => record
      case _ => throw new IllegalArgumentException("Expected an example with a serialized model")
    }

  private def restoreModel(example: SerializedModelExample, snapshot: ParameterSnapshot): FactorGraphModel = {
    val model = BinaryModelSerializer.loadFromBytes(example.modelBytes)
    val parameters = TrainerSupport.parameterSeq(model)
    require(
      parameters.size == snapshot.parameters.size,
      s"Parameter snapshot size ${snapshot.parameters.size} does not match model parameter count ${parameters.size}"
    )

    parameters.zip(snapshot.parameters).foreach { case (parameter, value) =>
      parameter.assign(value.toTensor)
      parameter.zeroGrad()
    }
    model
  }

  private def restoreExample(example: SerializedModelExample, model: FactorGraphModel): LBFGSExample = {
    val variablesById = model.variables.map(variable => variable.id -> variable).toMap

    example match {
      case discrete: SerializedDiscreteTargetsExample =>
        SupervisedInferenceExample(
          model,
          discrete.discreteTargets.map { case (variableId, target) =>
            variablesById(variableId).asInstanceOf[DiscreteVar] -> target
          }
        )

      case neural: SerializedNeuralTargetsExample =>
        SupervisedNeuralExample(
          model = model,
          discreteTargets = neural.discreteTargets.map { case (variableId, target) =>
            variablesById(variableId).asInstanceOf[DiscreteVar] -> target
          },
          tensorTargets = neural.tensorTargets.map { case (variableId, target) =>
            variablesById(variableId).asInstanceOf[TensorVar] -> target.toTensor
          }
        )
    }
  }

  private def shardExamples(
                             context: org.apache.ignite.compute.JobExecutionContext,
                             batch: SerializedLBFGSBatchRef,
                             parallelism: Int
                           ): Vector[SerializedLBFGSExample] = {
    if (parallelism <= 1) return fetchExamples(context, batch)

    // Reuse immutable inputs between L-BFGS evaluations. A new workload replaces this cache,
    // and soft references allow the worker to reclaim shard data under heap pressure.
    val workload = synchronized {
      cachedWorkload match {
        case Some(current) if current.tableName == batch.qualifiedTableName && current.id == batch.workloadId => current
        case _ =>
          val current = CachedWorkload(batch.qualifiedTableName, batch.workloadId)
          cachedWorkload = Some(current)
          current
      }
    }
    if (workload.shards.size() >= 16 && !workload.shards.containsKey(batch.itemKeys))
      workload.shards.clear()
    var examples = Vector.empty[SerializedLBFGSExample]
    workload.shards.compute(batch.itemKeys, (_, cached) => {
      examples = Option(cached).flatMap(reference => Option(reference.get())).getOrElse(fetchExamples(context, batch))
      new SoftReference(examples)
    })
    examples
  }

  private def fetchExamples(
                             context: org.apache.ignite.compute.JobExecutionContext,
                             batch: SerializedLBFGSBatchRef
                           ): Vector[SerializedLBFGSExample] = {
    val table = context.ignite().tables().table(org.apache.ignite.table.QualifiedName.parse(batch.qualifiedTableName))
    if (table == null) {
      throw new IllegalArgumentException(s"Distributed workload table ${batch.qualifiedTableName} does not exist")
    }

    val keys = batch.itemKeys.map(key => IgniteWorkloadStore.keyTuple(batch.workloadId, key))
    val values = table.keyValueView().getAll(null, keys.asJava)
    batch.itemKeys.zip(keys).map { case (itemKey, key) =>
      val value = values.get(key)
      if (value == null) {
        throw new IllegalArgumentException(
          s"Missing distributed workload item ${batch.workloadId}/$itemKey in table ${batch.qualifiedTableName}"
        )
      }
      SerializationSupport.decode[SerializedLBFGSExample](value.bytesValue(IgniteWorkloadStore.PayloadColumn))
    }
  }

  private def averageGradientSnapshots(gradients: Seq[TensorSnapshot]): TensorSnapshot = {
    val first = gradients.headOption.getOrElse(
      throw new IllegalArgumentException("Cannot average an empty gradient sequence")
    )
    val accumulator = Array.fill(first.values.length)(0.0)

    gradients.foreach { gradient =>
      require(
        gradient.values.length == accumulator.length,
        s"Gradient length mismatch, expected ${accumulator.length}, got ${gradient.values.length}"
      )
      var index = 0
      while (index < accumulator.length) {
        accumulator(index) += gradient.values(index)
        index += 1
      }
    }

    var index = 0
    while (index < accumulator.length) {
      accumulator(index) /= gradients.size.toDouble
      index += 1
    }

    TensorSnapshot(first.shape, accumulator.toIndexedSeq)
  }
}
