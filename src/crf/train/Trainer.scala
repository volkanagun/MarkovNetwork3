package crf.train

import crf.inference.{InferenceEngine, LoopyBP, MeanField}
import crf.factor.*
import crf.model.*
import crf.tensor.*
import crf.variable.*

import scala.util.Random

trait LBFGSExample {
  def model: FactorGraphModel
  def loss(inferenceFactory: () => InferenceEngine): Tensor
}

private object ExampleLosses {
  def discreteMarginalLoss(
                            beliefs: Map[Variable, Tensor],
                            discreteTargets: Map[DiscreteVar, Int]
                          ): Tensor = {
    val losses = discreteTargets.toSeq.map { case (variable, goldIndex) =>
      val selected = Backend.sumAll(Backend.mul(beliefs(variable), Backend.oneHot(goldIndex, variable.domainSize)))
      Backend.sub(Backend.scalar(1.0), selected)
    }
    losses.reduce(Backend.add)
  }
}

final case class SupervisedMeanFieldExample(
                                             model: FactorGraphModel,
                                             discreteTargets: Map[DiscreteVar, Int]
                                           ) extends LBFGSExample {
  override def loss(inferenceFactory: () => InferenceEngine): Tensor =
    ExampleLosses.discreteMarginalLoss(inferenceFactory().run(model).marginals, discreteTargets)
}

final case class SupervisedBPExample(
                                      model: FactorGraphModel,
                                      discreteTargets: Map[DiscreteVar, Int]
                                    ) extends LBFGSExample {
  override def loss(inferenceFactory: () => InferenceEngine): Tensor =
    ExampleLosses.discreteMarginalLoss(inferenceFactory().run(model).marginals, discreteTargets)
}

final case class SupervisedInferenceExample(
                                             model: FactorGraphModel,
                                             discreteTargets: Map[DiscreteVar, Int]
                                           ) extends LBFGSExample {
  override def loss(inferenceFactory: () => InferenceEngine): Tensor =
    ExampleLosses.discreteMarginalLoss(inferenceFactory().run(model).marginals, discreteTargets)
}

final case class SemiSupervisedBPExample(
                                          model: FactorGraphModel,
                                          discreteTargets: Map[DiscreteVar, Int],
                                          unlabeledDiscreteVariables: Seq[DiscreteVar]
                                        )

final case class SupervisedNeuralExample(
                                          model: FactorGraphModel,
                                          discreteTargets: Map[DiscreteVar, Int] = Map.empty,
                                          tensorTargets: Map[TensorVar, Tensor] = Map.empty
                                        ) extends LBFGSExample {
  override def loss(inferenceFactory: () => InferenceEngine): Tensor = {
    val factors = model.factors.collect { case factor: NeuralFactorLike => factor }
    factors.headOption.flatMap { first =>
      first.outputVariable match {
        case output: TensorVar => tensorTargets.get(output).flatMap(first.batchedSupervisedLoss(factors, _))
        case _ => None
      }
    }.getOrElse(meanFactorLoss(factors))
  }

  private def meanFactorLoss(factors: Seq[NeuralFactorLike]): Tensor = {
    val losses = factors.flatMap { factor =>
      factor.outputVariable match {
        case discreteVar: DiscreteVar =>
          discreteTargets.get(discreteVar).map { goldIndex =>
            factor.supervisedLoss(Backend.oneHot(goldIndex, discreteVar.domainSize))
          }

        case tensorVar: TensorVar =>
          tensorTargets.get(tensorVar).map(target => factor.supervisedLoss(target))

        case _ => None
      }
    }

    if (losses.isEmpty) {
      throw new IllegalArgumentException(
        "SupervisedNeuralExample did not match any neural factor outputs with provided targets"
      )
    }

    Backend.div(losses.reduce(Backend.add), Backend.scalar(losses.size.toDouble))
  }
}

final case class TrainingReport(
                                 losses: Seq[Double],
                                 backend: String
                               )

trait TrainingLogger {
  def log(message: String): Unit
}

object TrainingLogger {
  object Console extends TrainingLogger {
    override def log(message: String): Unit = {
      scala.Console.out.println(message)
      scala.Console.out.flush()
    }
  }

  object Silent extends TrainingLogger {
    override def log(message: String): Unit = ()
  }

  def fromVerbose(verbose: Boolean): TrainingLogger =
    if (verbose) Console else Silent
}

trait Trainer {
  def train(model: FactorGraphModel, data: Seq[Any]): Unit
}

private[crf] object TrainerSupport {
  def formatDurationMillis(durationNanos: Long): String = {
    val millis = durationNanos / 1000000L
    f"${millis / 1000.0}%.3fs"
  }

  def parameterSeq(model: FactorGraphModel): Seq[StorchParameterTensor] =
    model.parameters.map {
      case parameter: StorchParameterTensor => parameter
      case other =>
        throw new IllegalArgumentException(
          s"Only StorchParameterTensor is supported, got ${other.getClass.getName}"
        )
    }

  def flattenParameters(parameters: Seq[StorchParameterTensor]): Tensor =
    Backend.concat(
      parameters.map(parameter => Backend.reshape(parameter.value, Seq(parameter.value.shape.product))),
      axis = 0
    )

  def flattenGradients(parameters: Seq[StorchParameterTensor]): Tensor =
    Backend.concat(
      parameters.map { parameter =>
        val gradient = parameter.grad.getOrElse(Backend.zeros(parameter.value.shape))
        Backend.reshape(gradient, Seq(parameter.value.shape.product))
      },
      axis = 0
    )

  def assignParameters(parameters: Seq[StorchParameterTensor], flat: Tensor): Unit = {
    var offset = 0
    parameters.foreach { parameter =>
      val size = parameter.value.shape.product
      val slice = Backend.slice(flat, axis = 0, start = offset, end = offset + size)
      parameter.assign(Backend.reshape(slice, parameter.value.shape))
      offset += size
    }
  }

  def dot(a: Tensor, b: Tensor): Double =
    Backend.itemDouble(Backend.sumAll(Backend.mul(a, b)))

  def vectorNorm(x: Tensor): Double =
    math.sqrt(dot(x, x))

  def twoLoopRecursion(gradient: Tensor, history: Seq[(Tensor, Tensor, Double)]): Tensor = {
    if (history.isEmpty) {
      gradient
    } else {
      val reversed = history.reverse
      val alphas = scala.collection.mutable.ArrayBuffer.empty[Double]
      var q = gradient

      reversed.foreach { case (s, y, rho) =>
        val alpha = rho * dot(s, q)
        alphas += alpha
        q = Backend.sub(q, Backend.mulScalar(y, alpha))
      }

      val (lastS, lastY, _) = history.last
      val scalingDenominator = dot(lastY, lastY)
      val gamma =
        if (scalingDenominator <= 1e-12) 1.0
        else dot(lastS, lastY) / scalingDenominator

      var r = Backend.mulScalar(q, gamma)

      history.zip(alphas.reverse).foreach { case ((s, y, rho), alpha) =>
        val beta = rho * dot(y, r)
        r = Backend.add(r, Backend.mulScalar(s, alpha - beta))
      }

      r
    }
  }

  def assignmentState(
                       model: FactorGraphModel,
                       assignment: Map[DiscreteVar, Int]
                     ): Map[Variable, Tensor] =
    model.variables.map {
      case dv: DiscreteVar =>
        val label = assignment.getOrElse(
          dv,
          throw new IllegalArgumentException(s"Missing assignment for variable ${dv.id}")
        )
        dv -> Backend.oneHot(label, dv.domainSize)
      case ev: EmbeddingVar =>
        ev -> ev.currentEmbedding
      case other =>
        throw new UnsupportedOperationException(s"Unsupported variable type ${other.getClass.getName}")
    }.toMap
}

abstract class BaseLBFGSTrainer[E <: LBFGSExample](
                                                    inferenceFactory: () => InferenceEngine,
                                                    maxIterations: Int,
                                                    memorySize: Int,
                                                    initialStepSize: Double,
                                                    tolerance: Double,
                                                    batchSize: Int,
                                                    batchSeed: Long,
                                                    logger: TrainingLogger
                                                  ) extends Trainer {

  var lastReport: Option[TrainingReport] = None
  private val batchRandom = new Random(batchSeed)

  private final case class LineSearchResult(
                                             stepSize: Double,
                                             attempts: Int,
                                             accepted: Boolean
                                           )

  protected def castExamples(data: Seq[Any]): Seq[E]

  final override def train(model: FactorGraphModel, data: Seq[Any]): Unit =
    trainExamples(model, castExamples(data))

  final def trainExamples(model: FactorGraphModel, data: Seq[E]): TrainingReport = {
    require(data.nonEmpty, s"${getClass.getSimpleName} requires at least one training example")
    require(batchSize > 0, s"${getClass.getSimpleName} requires batchSize > 0, got $batchSize")

    val parameters = TrainerSupport.parameterSeq(model)
    val parameterCount = model.parameters.map(_.value.shape.product.toLong).sum
    val losses = scala.collection.mutable.ArrayBuffer.empty[Double]
    val history = scala.collection.mutable.ArrayBuffer.empty[(Tensor, Tensor, Double)]
    val trainingStart = System.nanoTime()
    val effectiveBatchSize = math.min(batchSize, data.size)

    logProgress(
      phase = "start",
      details =
        f"samples=${data.size}%d params=$parameterCount%d backend=${Backend.deviceName} " +
          f"max_iterations=$maxIterations%d batch_size=$effectiveBatchSize%d status=initial_evaluation"
    )

    var currentBatch = selectBatch(data, effectiveBatchSize)
    var x = TrainerSupport.flattenParameters(parameters)
    var (loss, grad) = evaluate(currentBatch, parameters, backward = true)
    losses += loss
    logProgress(
      phase = "init",
      details =
        f"samples=${data.size}%d batch_size=${currentBatch.size}%d params=$parameterCount%d backend=${Backend.deviceName} initial_loss=$loss%.6f grad_norm=${TrainerSupport.vectorNorm(grad)}%.6f"
    )

    var iteration = 0
    while (iteration < maxIterations && TrainerSupport.vectorNorm(grad) > tolerance) {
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
        if (history.size > memorySize) history.remove(0)
      }

      x = xNew
      loss = lossNew
      grad = gradNew
      iteration += 1

      logProgress(
        phase = s"iter=$iteration",
        details =
          f"samples=${data.size}%d batch_size=${currentBatch.size}%d loss=$loss%.6f grad_norm=${TrainerSupport.vectorNorm(grad)}%.6f " +
            f"step=${lineSearch.stepSize}%.6f line_search_attempts=${lineSearch.attempts}%d accepted=${lineSearch.accepted} " +
            s"elapsed=" + TrainerSupport.formatDurationMillis(System.nanoTime() - iterationStart)
      )

      currentBatch = selectBatch(data, effectiveBatchSize)
    }

    val report = TrainingReport(losses.toSeq, Backend.deviceName)
    lastReport = Some(report)
    logProgress(
      phase = "done",
      details =
        f"samples=${data.size}%d evals=${losses.size}%d final_loss=${losses.last}%.6f " +
          s"elapsed=" + TrainerSupport.formatDurationMillis(System.nanoTime() - trainingStart)
    )
    report
  }

  private def evaluate(
                        data: Seq[E],
                        parameters: Seq[StorchParameterTensor],
                        backward: Boolean
                      ): (Double, Tensor) = {
    parameters.foreach(_.zeroGrad())
    val scalarLoss = Backend.meanAll(datasetLoss(data))
    if (backward) {
      Backend.backward(scalarLoss)
      (Backend.itemDouble(scalarLoss), TrainerSupport.flattenGradients(parameters))
    } else {
      (Backend.itemDouble(scalarLoss), Backend.zeros(Seq(TrainerSupport.flattenParameters(parameters).shape.product)))
    }
  }

  private def backtrackingLineSearch(
                                      data: Seq[E],
                                      parameters: Seq[StorchParameterTensor],
                                      x: Tensor,
                                      loss: Double,
                                      grad: Tensor,
                                      direction: Tensor
                                    ): LineSearchResult = {
    val slope = TrainerSupport.dot(grad, direction)
    var step = initialStepSize
    var accepted = false
    var attempts = 0

    while (!accepted && attempts < 20) {
      TrainerSupport.assignParameters(parameters, Backend.add(x, Backend.mulScalar(direction, step)))
      val candidateLoss = evaluate(data, parameters, backward = false)._1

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

  private def datasetLoss(data: Seq[E]): Tensor = {
    val exampleLosses = data.map(_.loss(inferenceFactory))
    Backend.div(exampleLosses.reduce(Backend.add), Backend.scalar(data.size.toDouble))
  }

  private def selectBatch(data: Seq[E], effectiveBatchSize: Int): Seq[E] =
    if (effectiveBatchSize >= data.size) data
    else batchRandom.shuffle(data).take(effectiveBatchSize)

  protected def logProgress(phase: String, details: String): Unit =
    logger.log(s"[${getClass.getSimpleName}] $phase $details")
}

class LBFGSTrainer(
                          inferenceFactory: () => InferenceEngine =
                            DefaultLBFGSInference.createEngine,
                          maxIterations: Int = 50,
                          memorySize: Int = 10,
                          initialStepSize: Double = 1.0,
                          tolerance: Double = 1e-6,
                          batchSize: Int = Int.MaxValue,
                          batchSeed: Long = 0L,
                          logger: TrainingLogger = TrainingLogger.Console
                        ) extends BaseLBFGSTrainer[LBFGSExample](
  inferenceFactory,
  maxIterations,
  memorySize,
  initialStepSize,
  tolerance,
  batchSize,
  batchSeed,
  logger
) {

  def this(settings: LBFGSTrainerSettings) = this(
    settings.inferenceFactory, settings.maxIterations, settings.memorySize,
    settings.initialStepSize, settings.tolerance, settings.batchSize,
    settings.batchSeed, settings.logger
  )

  override protected def castExamples(data: Seq[Any]): Seq[LBFGSExample] =
    data.map {
      case example: LBFGSExample => example
      case other =>
        throw new IllegalArgumentException(
          s"LBFGSTrainer expects LBFGSExample, got ${other.getClass.getName}"
        )
    }
}

final class SampleRank(
                        inferenceFactory: () => LoopyBP = () => new LoopyBP(maxIterations = 10),
                        epochs: Int = 5,
                        stepSize: Double = 0.05,
                        confidenceThreshold: Double = 0.8,
                        unlabeledWeight: Double = 0.3,
                        margin: Double = 1.0,
                        seed: Long = 0L,
                        logger: TrainingLogger = TrainingLogger.Console
                      ) extends Trainer {

  var lastReport: Option[TrainingReport] = None
  private val random = new Random(seed)

  override def train(model: FactorGraphModel, data: Seq[Any]): Unit = {
    val examples = data.map {
      case example: SemiSupervisedBPExample => example
      case other =>
        throw new IllegalArgumentException(
          s"SampleRank expects SemiSupervisedBPExample, got ${other.getClass.getName}"
        )
    }
    trainExamples(model, examples)
  }

  def trainExamples(model: FactorGraphModel, data: Seq[SemiSupervisedBPExample]): TrainingReport = {
    val parameters = TrainerSupport.parameterSeq(model)
    val parameterCount = model.parameters.map(_.value.shape.product.toLong).sum
    val losses = scala.collection.mutable.ArrayBuffer.empty[Double]
    val trainingStart = System.nanoTime()
    var totalUpdates = 0

    logger.log(
      s"[${getClass.getSimpleName}] start " +
        s"samples=${data.size} params=$parameterCount backend=${Backend.deviceName} epochs=$epochs"
    )

    for (epoch <- 0 until epochs) {
      val epochStart = System.nanoTime()
      val epochLossStart = losses.size
      var epochUpdates = 0

      data.foreach { example =>
        val beliefs = inferenceFactory().run(example.model).marginals
        var current = randomAssignment(example.model)

        buildProposals(example, beliefs, current).foreach { proposal =>
          if (proposal.utility > assignmentUtility(example, beliefs, current)) {
            parameters.foreach(_.zeroGrad())
            val currentEnergy = example.model.totalTensorEnergy(TrainerSupport.assignmentState(example.model, current))
            val proposalEnergy = example.model.totalTensorEnergy(TrainerSupport.assignmentState(example.model, proposal.assignment))
            val rankingLoss = Backend.clampMin(
              Backend.addScalar(Backend.sub(currentEnergy, proposalEnergy), margin),
              0.0
            )
            losses += Backend.itemDouble(rankingLoss)
            Backend.backward(rankingLoss)
            parameters.foreach(_.update(stepSize))
            current = proposal.assignment
            epochUpdates += 1
            totalUpdates += 1
          }
        }
      }

      val epochLosses = losses.drop(epochLossStart)
      val epochLoss =
        if (epochLosses.isEmpty) 0.0
        else epochLosses.sum / epochLosses.size.toDouble

      logger.log(
        s"[${getClass.getSimpleName}] epoch=${epoch + 1} " +
          f"samples=${data.size}%d updates=$epochUpdates%d avg_loss=$epochLoss%.6f " +
          s"elapsed=" + TrainerSupport.formatDurationMillis(System.nanoTime() - epochStart)
      )
    }

    val report = TrainingReport(losses.toSeq, Backend.deviceName)
    lastReport = Some(report)
    val finalLoss =
      if (losses.isEmpty) 0.0
      else losses.last
    logger.log(
      s"[${getClass.getSimpleName}] done " +
        f"samples=${data.size}%d updates=$totalUpdates%d final_loss=$finalLoss%.6f " +
        s"elapsed=" + TrainerSupport.formatDurationMillis(System.nanoTime() - trainingStart)
    )
    report
  }

  private final case class Proposal(assignment: Map[DiscreteVar, Int], utility: Double)

  private def buildProposals(
                              example: SemiSupervisedBPExample,
                              beliefs: Map[Variable, Tensor],
                              current: Map[DiscreteVar, Int]
                            ): Seq[Proposal] = {
    val labeled = example.discreteTargets.toSeq.flatMap { case (variable, gold) =>
      if (current(variable) == gold) None
      else {
        val proposal = current.updated(variable, gold)
        Some(Proposal(proposal, assignmentUtility(example, beliefs, proposal)))
      }
    }

    val unlabeled = example.unlabeledDiscreteVariables.flatMap { variable =>
      val belief = beliefs(variable)
      val confidence = Backend.itemDouble(Backend.maxAll(belief))
      val predicted = Backend.itemLong(Backend.argmax(belief, axis = 0)).toInt
      if (confidence < confidenceThreshold || current(variable) == predicted) None
      else {
        val proposal = current.updated(variable, predicted)
        Some(Proposal(proposal, assignmentUtility(example, beliefs, proposal)))
      }
    }

    labeled ++ unlabeled
  }

  private def assignmentUtility(
                                 example: SemiSupervisedBPExample,
                                 beliefs: Map[Variable, Tensor],
                                 assignment: Map[DiscreteVar, Int]
                               ): Double = {
    val labeledScore =
      example.discreteTargets.count { case (variable, gold) => assignment(variable) == gold }.toDouble

    val unlabeledScore = example.unlabeledDiscreteVariables.map { variable =>
      val belief = beliefs(variable)
      val predicted = Backend.itemLong(Backend.argmax(belief, axis = 0)).toInt
      val confidence = Backend.itemDouble(Backend.maxAll(belief))
      if (confidence >= confidenceThreshold && assignment(variable) == predicted) {
        unlabeledWeight * confidence
      } else 0.0
    }.sum

    labeledScore + unlabeledScore
  }

  private def randomAssignment(model: FactorGraphModel): Map[DiscreteVar, Int] =
    model.variables.collect { case variable: DiscreteVar =>
      variable -> random.nextInt(variable.domainSize)
    }.toMap
}
