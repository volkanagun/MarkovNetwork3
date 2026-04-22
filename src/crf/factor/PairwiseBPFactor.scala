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
                            ) extends DiscretePairwiseLoopyBPMessages
  with PairwiseMeanFieldMessages[DiscreteVar, DiscreteVar] {

  override protected def pairwiseInteraction(context: Map[Variable, Tensor]): Tensor =
    table
}
