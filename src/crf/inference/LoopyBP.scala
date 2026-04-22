package crf.inference

import crf.model.*
import crf.variable.*
import crf.tensor.*
import crf.factor.*

import scala.collection.mutable

final class LoopyBP(
                     val maxIterations: Int = 10
                   ) extends InferenceEngine {

  private val varToFactor =
    mutable.Map.empty[(Variable, LoopyBPFactor), Tensor]

  private val factorToVar =
    mutable.Map.empty[(LoopyBPFactor, Variable), Tensor]

  override def initialize(model: FactorGraphModel): Unit = {
    varToFactor.clear()
    factorToVar.clear()

    val bpFactors = model.loopyBPFactors

    for {
      f <- bpFactors
      v <- f.variables
    } {
      val init = v match {
        case dv: DiscreteVar =>
          Backend.softmax(Backend.ones(Seq(dv.domainSize)), axis = 0)
        case tv: TensorVar =>
          baseTensorValue(tv)
        case _ =>
          throw new UnsupportedOperationException(
            s"Unsupported variable type for LoopyBP: ${v.getClass.getName}"
          )
      }

      varToFactor((v, f)) = init
      factorToVar((f, v)) = init
    }
  }

  override def marginals(model: FactorGraphModel): Map[Variable, Tensor] = {
    buildBeliefs(model)
  }

  override def run(model: FactorGraphModel): InferenceResult = {
    initialize(model)

    val bpFactors = model.loopyBPFactors

    for (_ <- 0 until maxIterations) {
      val currentBeliefs = buildBeliefs(model)

      for {
        f <- bpFactors
        v <- f.variables
      } {
        val msg = variableToFactorMessage(model, currentBeliefs, v, f)

        varToFactor((v, f)) = msg
      }

      for {
        f <- bpFactors
        v <- f.variables
      } {
        val incoming = f.variables.filterNot(_ == v).map(u => u -> varToFactor((u, f))).toMap
        val raw = f.factorToVariableMessage(v, incoming)
        factorToVar((f, v)) =
          v match {
            case _: DiscreteVar => Backend.softmax(raw, axis = 0)
            case _: TensorVar   => raw
            case other =>
              throw new UnsupportedOperationException(
                s"Unsupported variable type for LoopyBP: ${other.getClass.getName}"
              )
          }
      }
    }

    val finalMarginals = marginals(model)

    new InferenceResult {
      override def marginals: Map[Variable, Tensor] = finalMarginals
      override def decoding: Map[Variable, Any] =
        finalMarginals.map { case (v, belief) =>
          v -> Backend.argmax(belief, axis = 0)
        }
    }
  }

  private def buildBeliefs(model: FactorGraphModel): Map[Variable, Tensor] = {
    val bpFactors = model.loopyBPFactors

    val baseBeliefs = model.variables.map {
      case embedding: EmbeddingVar =>
        embedding -> embedding.currentEmbedding
      case v: DiscreteVar =>
        val incoming = bpFactors
          .filter(_.variables.contains(v))
          .flatMap(f => factorToVar.get((f, v)))

        val base =
          if (incoming.isEmpty) Backend.ones(Seq(v.domainSize))
          else incoming.reduce(Backend.add)

        v -> Backend.softmax(base, axis = 0)
      case tv: TensorVar =>
        val incoming = bpFactors
          .filter(_.variables.contains(tv))
          .flatMap(f => factorToVar.get((f, tv)))

        val base =
          if (incoming.isEmpty) baseTensorValue(tv)
          else incoming.reduce(Backend.add)

        tv -> base
      case other =>
        throw new UnsupportedOperationException(
          s"Unsupported variable type for LoopyBP: ${other.getClass.getName}"
        )
    }.toMap

    model.variables.collect { case v: DiscreteVar =>
      val mfScores = model.meanFieldFactors
        .filter(_.variables.contains(v))
        .map(_.meanFieldLocalScore(v, baseBeliefs))

      val incoming = bpFactors
        .filter(_.variables.contains(v))
        .flatMap(f => factorToVar.get((f, v)))

      val totalScore = (incoming ++ mfScores) match {
        case Nil          => Backend.ones(Seq(v.domainSize))
        case head :: Nil  => head
        case xs           => xs.reduce(Backend.add)
      }

      v -> Backend.softmax(totalScore, axis = 0)
    }.toMap ++ model.variables.collect { case tv: TensorVar =>
      val incoming = bpFactors
        .filter(_.variables.contains(tv))
        .flatMap(f => factorToVar.get((f, tv)))

      val total =
        if (incoming.isEmpty) baseTensorValue(tv)
        else incoming.reduce(Backend.add)

      tv -> total
    }.toMap
  }

  private def variableToFactorMessage(
                                       model: FactorGraphModel,
                                       currentBeliefs: Map[Variable, Tensor],
                                       variable: Variable,
                                       targetFactor: LoopyBPFactor
                                     ): Tensor = {
    variable match {
      case v: DiscreteVar =>
        val bpIncoming = model.loopyBPFactors
          .filter(f => f.variables.contains(v) && (f ne targetFactor))
          .map(f => factorToVar((f, v)))

        val mfIncoming = model.meanFieldFactors
          .filter(_.variables.contains(v))
          .map(_.meanFieldLocalScore(v, currentBeliefs))

        val total = (bpIncoming ++ mfIncoming) match {
          case Nil         => Backend.ones(Seq(v.domainSize))
          case head :: Nil => head
          case xs          => xs.reduce(Backend.add)
        }

        Backend.softmax(total, axis = 0)

      case tv: TensorVar =>
        val bpIncoming = model.loopyBPFactors
          .filter(f => f.variables.contains(tv) && (f ne targetFactor))
          .map(f => factorToVar((f, tv)))

        if (bpIncoming.isEmpty) currentBeliefs(tv)
        else bpIncoming.reduce(Backend.add)

      case other =>
        throw new UnsupportedOperationException(
          s"Unsupported variable type for LoopyBP: ${other.getClass.getName}"
        )
    }
  }

  private def baseTensorValue(variable: TensorVar): Tensor =
    variable match {
      case embedding: EmbeddingVar       => embedding.currentEmbedding
      case learnable: LearnableTensorVar => learnable.value
      case other                         => Backend.zeros(other.shape)
    }
}
