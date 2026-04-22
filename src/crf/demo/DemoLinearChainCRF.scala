package crf.demo

import crf.factor.*
import crf.model.*
import crf.tensor.*
import crf.variable.*

object DemoLinearChainCRF {

  def main(args: Array[String]): Unit = {
    val unary: Tensor = ???          // [32,50,10], typically emitted by encoder/NN
    val trans: ParameterTensor = ??? // [10,10]

    val template =
      new ModelTemplate[Unit, SequenceLabelVar]()({ builder =>
        builder.sequenceLabel(
          batchSize = 32,
          length = 50,
          numLabels = 10
        )
      }).withSubtemplates(
        new LinearChainCRFFactorTemplate(
          variable => Seq((variable, unary, trans)),
          parameters = Seq(trans)
        )
      )

    val instance = template.instantiate(())
    val y = instance.outputs
    val crfFactor = instance.model.factors.collectFirst { case factor: LinearChainCRFFactor => factor }.get

    val gold: Tensor = ??? // [32,50]

    val logZ = crfFactor.logPartition()
    val nll = crfFactor.negativeLogLikelihood(gold)
    val pred = crfFactor.viterbiDecode()

    println(y.id)
    println(logZ.shape)
    println(nll.shape)
    println(pred.shape)
  }
}
