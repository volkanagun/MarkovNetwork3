package crf.train

import crf.inference.{LoopyBP, MeanField}
import crf.factor.*
import crf.model.*
import crf.tensor.*
import crf.variable.*

import scala.util.Random

final case class SupervisedMeanFieldExample(
                                             model: FactorGraphModel,
                                             targets: Map[DiscreteVar, Int]
                                           )

final case class SupervisedBPExample(
                                      model: FactorGraphModel,
                                      targets: Map[DiscreteVar, Int]
                                    )

final case class SemiSupervisedBPExample(
                                          model: FactorGraphModel,
                                          labeledTargets: Map[DiscreteVar, Int],
                                          unlabeledVariables: Seq[DiscreteVar]
                                        )

final case class SupervisedNeuralExample(
                                          model: FactorGraphModel,
                                          discreteTargets: Map[DiscreteVar, Int] = Map.empty,
                                          tensorTargets: Map[TensorVar, Tensor] = Map.empty
                                        )

final case class TrainingReport(
                                 losses: Seq[Double],
                                 backend: String
                               )

trait Trainer {
  def train(model: FactorGraphModel, data: Seq[Any]): Unit
}

private object TrainerSupport {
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

abstract class BaseLBFGSTrainer[E](
                                    maxIterations: Int,
                                    memorySize: Int,
                                    initialStepSize: Double,
                                    tolerance: Double
                                  ) extends Trainer {

  var lastReport: Option[TrainingReport] = None

  protected def castExamples(data: Seq[Any]): Seq[E]
  protected def datasetLoss(data: Seq[E]): Tensor

  final override def train(model: FactorGraphModel, data: Seq[Any]): Unit =
    trainExamples(model, castExamples(data))

  final def trainExamples(model: FactorGraphModel, data: Seq[E]): TrainingReport = {
    require(data.nonEmpty, s"${getClass.getSimpleName} requires at least one training example")

    val parameters = TrainerSupport.parameterSeq(model)
    val losses = scala.collection.mutable.ArrayBuffer.empty[Double]
    val history = scala.collection.mutable.ArrayBuffer.empty[(Tensor, Tensor, Double)]

    var x = TrainerSupport.flattenParameters(parameters)
    var (loss, grad) = evaluate(data, parameters, backward = true)
    losses += loss

    var iteration = 0
    while (iteration < maxIterations && TrainerSupport.vectorNorm(grad) > tolerance) {
      val candidateDirection = Backend.neg(TrainerSupport.twoLoopRecursion(grad, history.toSeq))
      val direction =
        if (TrainerSupport.dot(grad, candidateDirection) < 0.0) candidateDirection
        else Backend.neg(grad)

      val stepSize = backtrackingLineSearch(data, parameters, x, loss, grad, direction)
      val xNew = Backend.add(x, Backend.mulScalar(direction, stepSize))
      TrainerSupport.assignParameters(parameters, xNew)

      val (lossNew, gradNew) = evaluate(data, parameters, backward = true)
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
    }

    val report = TrainingReport(losses.toSeq, Backend.deviceName)
    lastReport = Some(report)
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
                                    ): Double = {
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
      1e-3
    } else step
  }
}

final class LBFGSTrainer(
                          inferenceFactory: () => MeanField = () => new MeanField(maxIterations = 20, damping = 0.4),
                          maxIterations: Int = 50,
                          memorySize: Int = 10,
                          initialStepSize: Double = 1.0,
                          tolerance: Double = 1e-6
                        ) extends BaseLBFGSTrainer[SupervisedMeanFieldExample](
  maxIterations,
  memorySize,
  initialStepSize,
  tolerance
) {

  override protected def castExamples(data: Seq[Any]): Seq[SupervisedMeanFieldExample] =
    data.map {
      case example: SupervisedMeanFieldExample => example
      case other =>
        throw new IllegalArgumentException(
          s"LBFGSTrainer expects SupervisedMeanFieldExample, got ${other.getClass.getName}"
        )
    }

  override protected def datasetLoss(data: Seq[SupervisedMeanFieldExample]): Tensor = {
    val exampleLosses = data.map(exampleLoss)
    Backend.div(exampleLosses.reduce(Backend.add), Backend.scalar(data.size.toDouble))
  }

  private def exampleLoss(example: SupervisedMeanFieldExample): Tensor = {
    val beliefs = inferenceFactory().run(example.model).marginals
    val losses = example.targets.toSeq.map { case (variable, goldIndex) =>
      val selected = Backend.sumAll(Backend.mul(beliefs(variable), Backend.oneHot(goldIndex, variable.domainSize)))
      Backend.sub(Backend.scalar(1.0), selected)
    }
    losses.reduce(Backend.add)
  }
}

final class LBFGSNeuralTrainer(
                                maxIterations: Int = 50,
                                memorySize: Int = 10,
                                initialStepSize: Double = 1.0,
                                tolerance: Double = 1e-6
                              ) extends BaseLBFGSTrainer[SupervisedNeuralExample](
  maxIterations,
  memorySize,
  initialStepSize,
  tolerance
) {

  override protected def castExamples(data: Seq[Any]): Seq[SupervisedNeuralExample] =
    data.map {
      case example: SupervisedNeuralExample => example
      case other =>
        throw new IllegalArgumentException(
          s"LBFGSNeuralTrainer expects SupervisedNeuralExample, got ${other.getClass.getName}"
        )
    }

  override protected def datasetLoss(data: Seq[SupervisedNeuralExample]): Tensor = {
    val exampleLosses = data.map(exampleLoss)
    Backend.div(exampleLosses.reduce(Backend.add), Backend.scalar(data.size.toDouble))
  }

  private def exampleLoss(example: SupervisedNeuralExample): Tensor = {
    val losses = example.model.factors.collect { case factor: NeuralFactor => factor }.flatMap { factor =>
      factor.outputVariable match {
        case discreteVar: DiscreteVar =>
          example.discreteTargets.get(discreteVar).map { goldIndex =>
            factor.supervisedLoss(Backend.oneHot(goldIndex, discreteVar.domainSize))
          }

        case tensorVar: TensorVar =>
          example.tensorTargets.get(tensorVar).map(target => factor.supervisedLoss(target))

        case _ => None
      }
    }

    if (losses.isEmpty) {
      throw new IllegalArgumentException(
        "SupervisedNeuralExample did not match any NeuralFactor outputs with provided targets"
      )
    }

    Backend.div(losses.reduce(Backend.add), Backend.scalar(losses.size.toDouble))
  }
}

final class LBFGSBPTrainer(
                            inferenceFactory: () => LoopyBP = () => new LoopyBP(maxIterations = 12),
                            maxIterations: Int = 30,
                            memorySize: Int = 10,
                            initialStepSize: Double = 1.0,
                            tolerance: Double = 1e-6
                          ) extends BaseLBFGSTrainer[SupervisedBPExample](
  maxIterations,
  memorySize,
  initialStepSize,
  tolerance
) {

  override protected def castExamples(data: Seq[Any]): Seq[SupervisedBPExample] =
    data.map {
      case example: SupervisedBPExample => example
      case other =>
        throw new IllegalArgumentException(
          s"LBFGSBPTrainer expects SupervisedBPExample, got ${other.getClass.getName}"
        )
    }

  override protected def datasetLoss(data: Seq[SupervisedBPExample]): Tensor = {
    val exampleLosses = data.map(exampleLoss)
    Backend.div(exampleLosses.reduce(Backend.add), Backend.scalar(data.size.toDouble))
  }

  private def exampleLoss(example: SupervisedBPExample): Tensor = {
    val beliefs = inferenceFactory().run(example.model).marginals
    val losses = example.targets.toSeq.map { case (variable, goldIndex) =>
      val selected = Backend.sumAll(Backend.mul(beliefs(variable), Backend.oneHot(goldIndex, variable.domainSize)))
      Backend.sub(Backend.scalar(1.0), selected)
    }
    losses.reduce(Backend.add)
  }
}

final class SampleRank(
                        inferenceFactory: () => LoopyBP = () => new LoopyBP(maxIterations = 10),
                        epochs: Int = 5,
                        stepSize: Double = 0.05,
                        confidenceThreshold: Double = 0.8,
                        unlabeledWeight: Double = 0.3,
                        margin: Double = 1.0,
                        seed: Long = 0L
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
    val losses = scala.collection.mutable.ArrayBuffer.empty[Double]

    for (_ <- 0 until epochs; example <- data) {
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
        }
      }
    }

    val report = TrainingReport(losses.toSeq, Backend.deviceName)
    lastReport = Some(report)
    report
  }

  private final case class Proposal(assignment: Map[DiscreteVar, Int], utility: Double)

  private def buildProposals(
                              example: SemiSupervisedBPExample,
                              beliefs: Map[Variable, Tensor],
                              current: Map[DiscreteVar, Int]
                            ): Seq[Proposal] = {
    val labeled = example.labeledTargets.toSeq.flatMap { case (variable, gold) =>
      if (current(variable) == gold) None
      else {
        val proposal = current.updated(variable, gold)
        Some(Proposal(proposal, assignmentUtility(example, beliefs, proposal)))
      }
    }

    val unlabeled = example.unlabeledVariables.flatMap { variable =>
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
      example.labeledTargets.count { case (variable, gold) => assignment(variable) == gold }.toDouble

    val unlabeledScore = example.unlabeledVariables.map { variable =>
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
