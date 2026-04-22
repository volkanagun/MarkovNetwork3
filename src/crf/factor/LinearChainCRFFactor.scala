package crf.factor

import crf.variable.*
import crf.tensor.*

/**
 * Linear-chain CRF over a sequence label variable.
 *
 * Shapes:
 *   unaryPotentials: [B,T,K]
 *   transition.value: [K,K]
 *   labels: [B,T]
 *
 * Semantics:
 *   energy(y) = sum_t unary[b,t,y_t] + sum_{t>0} trans[y_{t-1}, y_t]
 *
 * This class owns exact chain-DP operations:
 *   - gold path energy
 *   - log partition
 *   - negative log likelihood
 *   - Viterbi decode
 *   - placeholders for exact marginals
 */
final class LinearChainCRFFactor(
                                  val variable: SequenceLabelVar,
                                  val unaryPotentials: Tensor,
                                  val transition: ParameterTensor
                                ) extends LinearChainFactor {

  private val B = variable.batchSize
  private val T = variable.length
  private val K = variable.numLabels

  override def variables: Seq[Variable] = Seq(variable)

  /**
   * Returns gold path energy for labels in state(variable).
   * Output shape: [B]
   */
  override def tensorEnergy(state: Map[Variable, Tensor]): Tensor = {
    val labels = state.getOrElse(
      variable,
      throw new IllegalArgumentException("Missing label tensor for SequenceLabelVar")
    )

    require(labels.shape == Seq(B, T), s"labels must have shape [B,T], got ${labels.shape}")
    require(unaryPotentials.shape == Seq(B, T, K), s"unaryPotentials must have shape [B,T,K], got ${unaryPotentials.shape}")
    require(transition.value.shape == Seq(K, K), s"transition must have shape [K,K], got ${transition.value.shape}")

    val unaryScore = Backend.gatherLastDim(unaryPotentials, labels) // [B,T]
    val unarySum   = Backend.sum(unaryScore, axis = 1)              // [B]

    if (T <= 1) unarySum
    else {
      val prev = Backend.slice(labels, axis = 1, start = 0, end = T - 1) // [B,T-1]
      val next = Backend.slice(labels, axis = 1, start = 1, end = T)     // [B,T-1]

      val transScore = Backend.gather2D(transition.value, prev, next)     // [B,T-1]
      val transSum   = Backend.sum(transScore, axis = 1)                  // [B]

      Backend.add(unarySum, transSum)
    }
  }

  /**
   * Forward algorithm in log-space.
   * Output shape: [B]
   */
  override def logPartition(): Tensor = {
    require(unaryPotentials.shape == Seq(B, T, K), s"unaryPotentials must have shape [B,T,K], got ${unaryPotentials.shape}")
    require(transition.value.shape == Seq(K, K), s"transition must have shape [K,K], got ${transition.value.shape}")

    // alpha_0 = unary[:,0,:] => [B,K]
    var alpha =
      Backend.squeeze(
        Backend.slice(unaryPotentials, axis = 1, start = 0, end = 1),
        axis = 1
      )

    var t = 1
    while (t < T) {
      val emit =
        Backend.squeeze(
          Backend.slice(unaryPotentials, axis = 1, start = t, end = t + 1),
          axis = 1
        ) // [B,K]

      val alphaExp = Backend.unsqueeze(alpha, axis = 2)              // [B,K,1]
      val transExp = Backend.unsqueeze(transition.value, axis = 0)   // [1,K,K]

      val scores   = Backend.add(alphaExp, transExp)                 // [B,K,K]
      val nextA    = Backend.logSumExp(scores, axis = 1)             // [B,K]

      alpha = Backend.add(nextA, emit)                               // [B,K]
      t += 1
    }

    Backend.logSumExp(alpha, axis = 1) // [B]
  }

  /**
   * Negative log-likelihood for gold labels.
   * Output shape: [B]
   */
  override def negativeLogLikelihood(labels: Tensor): Tensor = {
    val goldEnergy = tensorEnergy(Map(variable -> labels)) // [B]
    val logZ       = logPartition()                        // [B]
    Backend.sub(logZ, goldEnergy)                      // [B]
  }

  /**
   * Returns pairwise scores for transitions at every time step.
   * Output shape: [B,T-1,K,K]
   *
   * score[b,t,i,j] = alpha-style local transition score at edge t->t+1
   *                = transition[i,j] + unary[b,t+1,j]
   *
   * This is useful for BP-style edge computations or forward-backward support code.
   */
  def pairwiseEdgeScores(): Tensor = {
    if (T <= 1) {
      Backend.zeros(Seq(B, 0, K, K))
    } else {
      val nextUnary =
        Backend.slice(unaryPotentials, axis = 1, start = 1, end = T)   // [B,T-1,K]

      val nextUnaryExp = Backend.unsqueeze(nextUnary, axis = 2)         // [B,T-1,1,K]
      val transExp0    = Backend.unsqueeze(transition.value, axis = 0)  // [1,K,K]
      val transExp1    = Backend.unsqueeze(transExp0, axis = 0)         // [1,1,K,K]

      Backend.add(nextUnaryExp, transExp1)                              // [B,T-1,K,K]
    }
  }

  /**
   * Viterbi decoding in max-sum semiring.
   * Output shape: [B,T]
   *
   * Notes:
   * - This method assumes your backend can support the needed gather/stack operations.
   * - Backpointer handling is represented in a backend-friendly way but still abstract.
   */
  override def viterbiDecode(): Tensor = {
    require(unaryPotentials.shape == Seq(B, T, K), s"unaryPotentials must have shape [B,T,K], got ${unaryPotentials.shape}")
    require(transition.value.shape == Seq(K, K), s"transition must have shape [K,K], got ${transition.value.shape}")

    // delta at time 0: [B,K]
    var delta =
      Backend.squeeze(
        Backend.slice(unaryPotentials, axis = 1, start = 0, end = 1),
        axis = 1
      )

    val backpointers = scala.collection.mutable.ArrayBuffer.empty[Tensor]
    // each backpointer tensor shape: [B,K], indicating best previous state for each current state

    var t = 1
    while (t < T) {
      val emit =
        Backend.squeeze(
          Backend.slice(unaryPotentials, axis = 1, start = t, end = t + 1),
          axis = 1
        ) // [B,K]

      val deltaExp = Backend.unsqueeze(delta, axis = 2)               // [B,K,1]
      val transExp = Backend.unsqueeze(transition.value, axis = 0)    // [1,K,K]

      val scores   = Backend.add(deltaExp, transExp)                  // [B,K,K]
      val bestPrev = Backend.argmax(scores, axis = 1)                 // [B,K]
      val bestVal  = Backend.max(scores, axis = 1)                    // [B,K]

      backpointers += bestPrev
      delta = Backend.add(bestVal, emit)
      t += 1
    }

    // final best state per batch: [B]
    var y =
      Backend.argmax(delta, axis = 1)

    val reversedStates = scala.collection.mutable.ArrayBuffer.empty[Tensor]
    reversedStates += y

    var bpIndex = backpointers.length - 1
    while (bpIndex >= 0) {
      val bp = backpointers(bpIndex)                        // [B,K]
      y = Backend.gatherBatchLastDim(bp, y)             // [B]
      reversedStates += y
      bpIndex -= 1
    }

    // reversedStates currently contains y_T, y_{T-1}, ..., y_1
    Backend.stack(reversedStates.reverse.toSeq, axis = 1) // [B,T]
  }

  /**
   * Exact node marginals.
   *
   * Final architectural decision:
   * - keep this method on the factor
   * - implement via forward-backward later
   *
   * Expected output shape: [B,T,K]
   */
  override def nodeMarginals(): Tensor =
    throw new NotImplementedError(
      "nodeMarginals() should be implemented via forward-backward in LinearChainCRFFactor"
    )

  /**
   * Exact edge marginals.
   *
   * Expected output shape: [B,T-1,K,K]
   */
  override def edgeMarginals(): Tensor =
    throw new NotImplementedError(
      "edgeMarginals() should be implemented via forward-backward in LinearChainCRFFactor"
    )
}