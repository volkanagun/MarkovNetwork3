package crf.distributed

import crf.inference.{InferenceEngine, LoopyBP, MeanField}
import crf.io.BinaryModelSerializer
import crf.model.FactorGraphModel
import crf.tensor.{Backend, StorchParameterTensor, Tensor}
import crf.train.*
import crf.variable.{DiscreteVar, TensorVar, Variable}

import java.io.Serializable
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
                                                  logger: TrainingLogger = TrainingLogger.Console
                                                ) extends Serializable

final class DistributedLBFGSTrainer(
                                      val settings: DistributedLBFGSTrainerSettings = DistributedLBFGSTrainerSettings()
                                    ) extends Trainer {

  var lastReport: Option[TrainingReport] = None
  private val batchRandom = new Random(settings.batchSeed)

  private final case class LineSearchResult(
                                             stepSize: Double,
                                             attempts: Int,
                                             accepted: Boolean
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
                     workload: PreparedWorkload[SerializedLBFGSExample]
                   ): TrainingReport = {
    require(workload.summary.itemCount > 0, "DistributedLBFGSTrainer requires at least one prepared example")
    require(settings.batchSize > 0, s"DistributedLBFGSTrainer requires batchSize > 0, got ${settings.batchSize}")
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

    logProgress(
      phase = "start",
      details =
        f"samples=${workload.summary.itemCount}%d params=$parameterCount%d backend=${Backend.deviceName} " +
          f"max_iterations=${settings.maxIterations}%d parallel_batch_size=$effectiveBatchSize%d shard_batch_size=$shardBatchSize%d " +
          f"mode=${workload.executionMode} status=initial_evaluation"
    )

    var currentBatch = selectBatch(workload, effectiveBatchSize)
    var x = TrainerSupport.flattenParameters(parameters)
    var (loss, grad) = evaluate(currentBatch, parameters, backward = true)
    losses += loss

    logProgress(
      phase = "init",
      details =
        f"samples=${workload.summary.itemCount}%d batch_size=${batchSizeOf(currentBatch)}%d params=$parameterCount%d backend=${Backend.deviceName} " +
          f"initial_loss=$loss%.6f grad_norm=${TrainerSupport.vectorNorm(grad)}%.6f mode=${workload.executionMode}"
    )

    var iteration = 0
    while (iteration < settings.maxIterations && TrainerSupport.vectorNorm(grad) > settings.tolerance) {
      val iterationStart = System.nanoTime()
      val candidateDirection = Backend.neg(TrainerSupport.twoLoopRecursion(grad, history.toSeq))
      val direction =
        if (TrainerSupport.dot(grad, candidateDirection) < 0.0) candidateDirection
        else Backend.neg(grad)

      val lineSearch = backtrackingLineSearch(currentBatch, parameters, x, loss, grad, direction)
      val xNew = Backend.add(x, Backend.mulScalar(direction, lineSearch.stepSize))
      TrainerSupport.assignParameters(parameters, xNew)

      val (lossNew, gradNew) = evaluate(currentBatch, parameters, backward = true)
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
                        backward: Boolean
                      ): (Double, Tensor) = {
    val snapshot = ParameterSnapshot.fromParameters(parameters)
    val shardSize = math.max(1, math.min(settings.batchSize, batchSizeOf(workload)))

    if (workload.executionMode == DistributedExecutionMode.Ignite && batchSizeOf(workload) > shardSize) {
      return evaluateIgniteShards(workload, snapshot, shardSize, backward)
    }

    if (backward) {
      val report = IgniteDistributedRuntime.run(
        workload,
        EvaluateWithGradientOperation(snapshot, settings.inference)
      )
      val averageLoss = report.results.map(_.loss).sum / report.results.size.toDouble
      val avgGradient = averageGradients(report.results.map(_.gradient))
      (averageLoss, avgGradient.toTensor)
    } else {
      val report = IgniteDistributedRuntime.run(
        workload,
        EvaluateLossOnlyOperation(snapshot, settings.inference)
      )
      val averageLoss = report.results.map(_.loss).sum / report.results.size.toDouble
      val shape = Seq(snapshot.flatParameterLength)
      (averageLoss, Backend.zeros(shape))
    }
  }

  private def evaluateIgniteShards(
                                    workload: PreparedWorkload[SerializedLBFGSExample],
                                    snapshot: ParameterSnapshot,
                                    shardSize: Int,
                                    backward: Boolean
                                  ): (Double, Tensor) = {
    val tableName = workload.resourceName.getOrElse(
      throw new IllegalStateException("Ignite workload is missing its table name")
    )
    val currentWorkloadId = workload.workloadId.getOrElse(
      throw new IllegalStateException("Ignite workload is missing its workload id")
    )
    val shardRefs = workload.keys.grouped(shardSize).map { keys =>
      SerializedLBFGSBatchRef(tableName, currentWorkloadId, keys.toVector)
    }.toVector

    val shardWorkload = IgniteDistributedRuntime.prepareIgniteStreaming(
      shardRefs.iterator,
      settings = workload.settings,
      expectedRuns = 1,
      broadcastBytesPerRun = snapshot.estimatedBytes,
      decisionReason = s"chunked Ignite evaluation: ${shardRefs.size} shards x up to $shardSize examples"
    )

    try {
      if (backward) {
        val report = IgniteDistributedRuntime.run(
          shardWorkload,
          EvaluateBatchWithGradientOperation(snapshot, settings.inference)
        )
        val averageLoss = weightedAverageLoss(report.results)
        val avgGradient = weightedAverageGradients(report.results)
        (averageLoss, avgGradient.toTensor)
      } else {
        val report = IgniteDistributedRuntime.run(
          shardWorkload,
          EvaluateBatchLossOnlyOperation(snapshot, settings.inference)
        )
        val averageLoss = weightedAverageLoss(report.results)
        val shape = Seq(snapshot.flatParameterLength)
        (averageLoss, Backend.zeros(shape))
      }
    } finally shardWorkload.close()
  }

  private def backtrackingLineSearch(
                                      workload: PreparedWorkload[SerializedLBFGSExample],
                                      parameters: Seq[StorchParameterTensor],
                                      x: Tensor,
                                      loss: Double,
                                      grad: Tensor,
                                      direction: Tensor
                                    ): LineSearchResult = {
    val slope = TrainerSupport.dot(grad, direction)
    var step = settings.initialStepSize
    var accepted = false
    var attempts = 0

    while (!accepted && attempts < 20) {
      TrainerSupport.assignParameters(parameters, Backend.add(x, Backend.mulScalar(direction, step)))
      val candidateLoss = evaluate(workload, parameters, backward = false)._1

      if (candidateLoss <= loss + 1e-4 * step * slope) accepted = true
      else {
        step *= 0.5
        attempts += 1
      }
    }

    if (!accepted) {
      TrainerSupport.assignParameters(parameters, x)
      LineSearchResult(1e-3, attempts, accepted = false)
    } else LineSearchResult(step, attempts + 1, accepted = true)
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
            localItems = Vector.empty,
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

sealed trait SerializedLBFGSExample extends Serializable {
  def modelBytes: Array[Byte]
}

final case class SerializedDiscreteTargetsExample(
                                                   modelBytes: Array[Byte],
                                                   discreteTargets: Map[Long, Int]
                                                 ) extends SerializedLBFGSExample

final case class SerializedNeuralTargetsExample(
                                                 modelBytes: Array[Byte],
                                                 discreteTargets: Map[Long, Int],
                                                 tensorTargets: Map[Long, TensorSnapshot]
                                               ) extends SerializedLBFGSExample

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
                                                    gradient: TensorSnapshot
                                                  ) extends SerializedBatchLossEvaluation

final case class SerializedBatchLossOnlyEvaluation(
                                                    count: Int,
                                                    loss: Double
                                                  ) extends SerializedBatchLossEvaluation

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
                                                             inference: DistributedInferenceSettings
                                                           ) extends DistributedContextFunction[
  SerializedLBFGSBatchRef,
  SerializedBatchGradientEvaluation
] {
  override def apply(context: org.apache.ignite.compute.JobExecutionContext, value: SerializedLBFGSBatchRef): SerializedBatchGradientEvaluation =
    SerializedLBFGSExample.evaluateBatchWithGradient(context, value, snapshot, inference)
}

private final case class EvaluateBatchLossOnlyOperation(
                                                         snapshot: ParameterSnapshot,
                                                         inference: DistributedInferenceSettings
                                                       ) extends DistributedContextFunction[
  SerializedLBFGSBatchRef,
  SerializedBatchLossOnlyEvaluation
] {
  override def apply(context: org.apache.ignite.compute.JobExecutionContext, value: SerializedLBFGSBatchRef): SerializedBatchLossOnlyEvaluation =
    SerializedLBFGSExample.evaluateBatchLossOnly(context, value, snapshot, inference)
}

object SerializedLBFGSExample {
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
    val model = restoreModel(example, snapshot)
    val parameters = TrainerSupport.parameterSeq(model)
    parameters.foreach(_.zeroGrad())
    val loss = restoreExample(example, model).loss(() => inference.createEngine())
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
    val model = restoreModel(example, snapshot)
    val loss = restoreExample(example, model).loss(() => inference.createEngine())
    SerializedLossEvaluation(Backend.itemDouble(loss))
  }

  def evaluateBatchWithGradient(
                                 context: org.apache.ignite.compute.JobExecutionContext,
                                 batch: SerializedLBFGSBatchRef,
                                 snapshot: ParameterSnapshot,
                                 inference: DistributedInferenceSettings
                               ): SerializedBatchGradientEvaluation = {
    require(batch.itemKeys.nonEmpty, "Cannot evaluate an empty distributed training batch")
    val evaluations = batch.itemKeys.map { key =>
      evaluateWithGradient(fetchExample(context, batch, key), snapshot, inference)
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
                             inference: DistributedInferenceSettings
                           ): SerializedBatchLossOnlyEvaluation = {
    require(batch.itemKeys.nonEmpty, "Cannot evaluate an empty distributed training batch")
    val losses = batch.itemKeys.map { key =>
      evaluateLossOnly(fetchExample(context, batch, key), snapshot, inference).loss
    }

    SerializedBatchLossOnlyEvaluation(
      count = losses.size,
      loss = losses.sum / losses.size.toDouble
    )
  }

  private def restoreModel(example: SerializedLBFGSExample, snapshot: ParameterSnapshot): FactorGraphModel = {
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

  private def restoreExample(example: SerializedLBFGSExample, model: FactorGraphModel): LBFGSExample = {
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

  private def fetchExample(
                            context: org.apache.ignite.compute.JobExecutionContext,
                            batch: SerializedLBFGSBatchRef,
                            key: Long
                          ): SerializedLBFGSExample = {
    val table = context.ignite().tables().table(org.apache.ignite.table.QualifiedName.parse(batch.qualifiedTableName))
    if (table == null) {
      throw new IllegalArgumentException(s"Distributed workload table ${batch.qualifiedTableName} does not exist")
    }

    val value = table.keyValueView().get(null, IgniteWorkloadStore.keyTuple(batch.workloadId, key))
    if (value == null) {
      throw new IllegalArgumentException(
        s"Missing distributed workload item ${batch.workloadId}/$key in table ${batch.qualifiedTableName}"
      )
    }

    SerializationSupport.decode[SerializedLBFGSExample](value.bytesValue(IgniteWorkloadStore.PayloadColumn))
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
