package crf.demo

import crf.variable.*
import crf.factor.*
import crf.model.*
import crf.tensor.*

object DemoLinearChainCRF {

  def main(args: Array[String]): Unit = {
    val model = new FactorGraphModel

    val y = SequenceLabelVar(
      id = 1L,
      batchSize = 32,
      length = 50,
      numLabels = 10
    )

    val unary: Tensor = ???          // [32,50,10], typically emitted by encoder/NN
    val trans: ParameterTensor = ??? // [10,10]

    val crfFactor = new LinearChainCRFFactor(
      variable = y,
      unaryPotentials = unary,
      transition = trans
    )

    model.addVariable(y)
    model.addFactor(crfFactor)
    model.addParameter(trans)

    val gold: Tensor = ??? // [32,50]

    val logZ = crfFactor.logPartition()
    val nll  = crfFactor.negativeLogLikelihood(gold)
    val pred = crfFactor.viterbiDecode()

    println(logZ.shape)
    println(nll.shape)
    println(pred.shape)
  }
}