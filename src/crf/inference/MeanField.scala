package crf.inference

import crf.model.*
import crf.variable.*
import crf.tensor.*
import crf.factor.*

import scala.collection.mutable

final class MeanField(
                       val maxIterations: Int = 10,
                       val damping: Double = 0.0,
                       val tolerance: Double = 1e-4
                     ) extends InferenceEngine {

  private val q = mutable.Map.empty[Variable, Tensor]

  override def initialize(model: FactorGraphModel): Unit = {
    q.clear()

    model.variables.foreach {
      case v: DiscreteVar =>
        val init = Backend.ones(Seq(v.domainSize))
        q(v) = Backend.softmax(init, axis = 0)

      case v: EmbeddingVar =>
        q(v) = v.currentEmbedding

      case v: TensorVar =>
        throw new UnsupportedOperationException(
          s"MeanField default initialization does not support TensorVar ${v.id}. " +
            s"Define a custom variational family / initializer."
        )

      case v =>
        throw new UnsupportedOperationException(
          s"MeanFieldInference does not know how to initialize variable ${v.id} of type ${v.getClass.getName}"
        )
    }
  }

  override def marginals(model: FactorGraphModel): Map[Variable, Tensor] =
    q.toMap

  override def run(model: FactorGraphModel): InferenceResult = {
    initialize(model)

    val mfFactors = model.meanFieldFactors

    if (mfFactors.isEmpty) {
      throw new IllegalArgumentException(
        "MeanFieldInference requires at least one factor implementing MeanFieldFactor"
      )
    }

    var iter = 0
    var converged = false

    while (iter < maxIterations && !converged) {
      var maxDelta = 0.0

      for (v <- model.variables) {
        v match {
          case _: EmbeddingVar =>
          case _: TensorVar =>
          case _: DiscreteVar =>
            val relevant = mfFactors.filter(_.variables.contains(v))

            if (relevant.nonEmpty) {
              val localScores =
                relevant.map(_.meanFieldLocalScore(v, q.toMap))

              val summedScore =
                if (localScores.length == 1) localScores.head
                else localScores.reduce(Backend.add)

              val normalized = Backend.softmax(summedScore, axis = 0)

              val updated =
                if (damping > 0.0) damp(q(v), normalized, damping)
                else normalized

              val delta = estimateDelta(q(v), updated)
              if (delta > maxDelta) maxDelta = delta

              q(v) = updated
            }
        }
      }

      converged = maxDelta < tolerance
      iter += 1
    }

    new InferenceResult {
      override def marginals: Map[Variable, Tensor] = q.toMap

      override def decoding: Map[Variable, Any] =
        q.toMap.map { case (v, belief) =>
          v match {
            case dv: DiscreteVar =>
              v -> Backend.argmax(belief, axis = 0)
            case _ =>
              v -> belief
          }
        }
    }
  }

  /**
   * Damped update:
   *   q_new <- (1 - lambda) * q_old + lambda * q_proposed
   */
  private def damp(oldQ: Tensor, newQ: Tensor, lambda: Double): Tensor = {
    val lhs = Backend.mulScalar(oldQ, 1.0 - lambda)
    val rhs = Backend.mulScalar(newQ, lambda)
    Backend.add(lhs, rhs)
  }

  /**
   * Backend-specific convergence metric placeholder.
   * Replace with L1 / max-abs / KL if your backend supports it.
   */
  private def estimateDelta(oldQ: Tensor, newQ: Tensor): Double = {
    val diff = Backend.sub(newQ, oldQ)
    math.sqrt(Backend.itemDouble(Backend.sumAll(Backend.mul(diff, diff))))
  }
}
