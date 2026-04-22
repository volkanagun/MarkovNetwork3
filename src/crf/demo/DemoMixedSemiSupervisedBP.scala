package crf.demo

import crf.factor.*
import crf.inference.LoopyBP
import crf.model.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoMixedSemiSupervisedBP {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int])
  private final case class Outputs(labels: Seq[DiscreteVar], embeddings: Seq[LookupVar])

  def main(args: Array[String]): Unit = {
    val random = new Random(29L)

    val numLabels = 3
    val vocabSize = 9
    val embeddingDim = 8
    val trainSize = 24
    val testSize = 8

    val template = modelTemplate(
      vocabSize = vocabSize,
      embeddingDim = embeddingDim,
      numLabels = numLabels
    )
    val sharedModel = template.sharedModel

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels))

    val semiSupervised = trainData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, idx.toLong)
      SemiSupervisedBPExample(
        model = instance.model,
        discreteTargets = Map(instance.outputs.labels(0) -> example.labels(0), instance.outputs.labels(1) -> example.labels(1)),
        unlabeledDiscreteVariables = Seq(instance.outputs.labels(2))
      )
    }

    val trainer = new SampleRank(
      inferenceFactory = () => new LoopyBP(maxIterations = 10),
      epochs = 8,
      stepSize = 0.05,
      confidenceThreshold = 0.55,
      unlabeledWeight = 0.25
    )
    val report = trainer.trainExamples(sharedModel, semiSupervised)

    val inference = new LoopyBP(maxIterations = 12)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 10000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predicted = instance.outputs.labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / testData.size

    println(s"Backend: ${report.backend}")
    println(f"Mixed semi-supervised SampleRank loss: first=${report.losses.headOption.getOrElse(0.0)}%.4f last=${report.losses.lastOption.getOrElse(0.0)}%.4f updates=${report.losses.size}")
    println(f"Mixed-factor loopy-BP accuracy: ${accuracy * 100.0}%.2f%%")
    println("Model mixes BP pairwise factors with mean-field unary and triadic factors in the same graph.")
  }

  private def sampleExample(random: Random, numLabels: Int): SyntheticExample = {
    val y1 = random.nextInt(numLabels)
    val y2 = (y1 + random.nextInt(numLabels)) % numLabels
    val y3 = (y1 + y2) % numLabels

    val token1 = y1 + numLabels * random.nextInt(3)
    val token2 = y2 + numLabels * random.nextInt(3)
    val token3 = y3 + numLabels * random.nextInt(3)

    SyntheticExample(Seq(token1, token2, token3), Seq(y1, y2, y3))
  }

  private def modelTemplate(
                             vocabSize: Int,
                             embeddingDim: Int,
                             numLabels: Int
                           ): ModelTemplate[SyntheticExample, Outputs] = {
    val tokenEmbeddings =
      LookupTensorStateTemplate.randn[Outputs](vocabSize, Seq(embeddingDim), scale = 0.25)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val pair12 = Parameters.randn(Seq(numLabels, numLabels), scale = 0.1)
    val pair23 = Parameters.randn(Seq(numLabels, numLabels), scale = 0.1)
    val triadic = Parameters.randn(Seq(numLabels, numLabels, numLabels), scale = 0.08)

    new ModelTemplate[SyntheticExample, Outputs]()({ builder =>
      Outputs(
        labels = builder.discreteSeq(3, numLabels),
        embeddings = builder.lookupSeq(builder.example.tokens, tokenEmbeddings)
      )
    }).withSubtemplates(
      tokenEmbeddings,
      new AlignedLabelEmbeddingFactorTemplate(
        labels = _.labels,
        embeddings = _.embeddings,
        projections = Seq(unary1, unary2, unary3)
      ),
      new ChainPairwiseBPFactorTemplate(
        variables = _.labels,
        tables = Seq(pair12, pair23)
      ),
      new SingleDenseTableFactorTemplate(
        variables = _.labels,
        table = triadic
      )
    )
  }
}
