package crf.factor

import crf.variable.*
import crf.tensor.*

/**
 * Pairwise discrete factor with score table [K1,K2].
 *
 * table(i,j) is the log-potential / energy contribution between v1=i and v2=j.
 */
final class PairwiseBPFactor(
                              val v1: DiscreteVar,
                              val v2: DiscreteVar,
                              val table: Tensor
                            ) extends LoopyBPFactor {

  override def variables: Seq[Variable] = Seq(v1, v2)

  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val x1 = state.getOrElse(v1, throw new IllegalArgumentException(s"Missing state for variable ${v1.id}"))
    val x2 = state.getOrElse(v2, throw new IllegalArgumentException(s"Missing state for variable ${v2.id}"))
    Backend.einsum("ij,i,j->", Seq(table, x1, x2))
  }

  /**
   * incomingVarToFactor contains only non-target neighboring variable messages.
   *
   * Returned message shape:
   *   if target == v1 => [K1]
   *   if target == v2 => [K2]
   */
  override def factorToVariableMessage(
                                        target: Variable,
                                        incomingVarToFactor: Map[Variable, Tensor]
                                      ): Tensor = {
    if (target == v1) {
      val msgFromV2 = incomingVarToFactor.getOrElse(
        v2,
        throw new IllegalArgumentException(s"Missing incoming message from variable ${v2.id}")
      ) // [K2]

      // log-message to v1:
      // out(i) = logsumexp_j ( table(i,j) + msgFromV2(j) )
      val msgExp = Backend.unsqueeze(msgFromV2, axis = 0) // [1,K2]
      val scores = Backend.add(table, msgExp)             // [K1,K2]
      Backend.logSumExp(scores, axis = 1)                 // [K1]

    } else if (target == v2) {
      val msgFromV1 = incomingVarToFactor.getOrElse(
        v1,
        throw new IllegalArgumentException(s"Missing incoming message from variable ${v1.id}")
      ) // [K1]

      // out(j) = logsumexp_i ( table(i,j) + msgFromV1(i) )
      val msgExp = Backend.unsqueeze(msgFromV1, axis = 1) // [K1,1]
      val scores = Backend.add(table, msgExp)             // [K1,K2]
      Backend.logSumExp(scores, axis = 0)                 // [K2]

    } else {
      throw new IllegalArgumentException(
        s"Target variable ${target.id} is not part of this factor"
      )
    }
  }
}
