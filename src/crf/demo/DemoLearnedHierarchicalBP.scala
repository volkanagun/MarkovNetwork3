package crf.demo

import crf.inference.LoopyBP
import crf.model.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

import scala.util.Random

object DemoLearnedHierarchicalBP {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int], hidden: Int)
  private final case class Outputs(
                                    labels: Seq[DiscreteVar],
                                    hidden: DiscreteVar,
                                    embeddings: Seq[LookupVar]
                                  )

  def main(args: Array[String]): Unit = {
    val random = new Random(23L)

    val numLabels = 3
    val hiddenStates = 4
    val vocabSize = 9
    val embeddingDim = 8
    val trainSize = 30
    val testSize = 10

    val template = modelTemplate(
      vocabSize = vocabSize,
      embeddingDim = embeddingDim,
      numLabels = numLabels,
      hiddenStates = hiddenStates
    )
    val sharedModel = template.sharedModel

    val trainData = Vector.fill(trainSize)(sampleExample(random, numLabels, hiddenStates))
    val testData = Vector.fill(testSize)(sampleExample(random, numLabels, hiddenStates))

    val trainingExamples = trainData.zipWithIndex.map { case (example, idx) =>
      template.supervisedInferenceExampleWithId(example, idx.toLong) { (currentExample, outputs) =>
        outputs.labels.zip(currentExample.labels).toMap
      }
    }

    val trainer = new LBFGSTrainer(
      inferenceFactory = () => new LoopyBP(maxIterations = 10),
      maxIterations = 10,
      initialStepSize = 0.7
    )
    val report = trainer.trainExamples(sharedModel, trainingExamples)

    val inference = new LoopyBP(maxIterations = 12)
    val accuracy = testData.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, 10000L + idx)
      val beliefs = inference.run(instance.model).marginals
      val predicted = instance.outputs.labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / testData.size

    println(s"Backend: ${report.backend}")
    println(f"Learned loopy-BP loss: first=${report.losses.head}%.4f last=${report.losses.last}%.4f evals=${report.losses.size}")
    println(f"Learned loopy-BP accuracy: ${accuracy * 100.0}%.2f%%")
  }

  private def sampleExample(random: Random, numLabels: Int, hiddenStates: Int): SyntheticExample = {
    val hidden = random.nextInt(hiddenStates)
    val y1 = hidden % numLabels
    val y2 = (hidden + 1) % numLabels
    val y3 = (y1 + y2) % numLabels

    val token1 = y1 + numLabels * random.nextInt(3)
    val token2 = y2 + numLabels * random.nextInt(3)
    val token3 = y3 + numLabels * random.nextInt(3)

    SyntheticExample(Seq(token1, token2, token3), Seq(y1, y2, y3), hidden)
  }

  private def modelTemplate(
                             vocabSize: Int,
                             embeddingDim: Int,
                             numLabels: Int,
                             hiddenStates: Int
                           ): ModelTemplate[SyntheticExample, Outputs] = {
    val tokenEmbeddings =
      LookupTensorStateTemplate.randn[Outputs](vocabSize, Seq(embeddingDim), scale = 0.25)
    val unary1 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary2 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val unary3 = Parameters.randn(Seq(embeddingDim, numLabels), scale = 0.15)
    val leftToHidden = Parameters.randn(Seq(embeddingDim, numLabels, hiddenStates), scale = 0.15)
    val rightToHidden = Parameters.randn(Seq(embeddingDim, numLabels, hiddenStates), scale = 0.15)
    val hiddenToThird = Parameters.randn(Seq(embeddingDim, hiddenStates, numLabels), scale = 0.15)

    new ModelTemplate[SyntheticExample, Outputs]()({ builder =>
      Outputs(
        labels = builder.discreteSeq(3, numLabels),
        hidden = builder.discrete(hiddenStates),
        embeddings = builder.lookupSeq(builder.example.tokens, tokenEmbeddings)
      )
    }).withSubtemplates(
      tokenEmbeddings,
      new AlignedUnaryEmbeddingBPFactorTemplate(
        variables = _.labels,
        embeddings = _.embeddings,
        projections = Seq(unary1, unary2, unary3)
      ),
      new AlignedEmbeddingPairwiseBPFactorTemplate(
        leftVariables = outputs => Seq(outputs.labels(0), outputs.labels(1), outputs.hidden),
        rightVariables = outputs => Seq(outputs.hidden, outputs.hidden, outputs.labels(2)),
        embeddings = _.embeddings,
        projections = Seq(leftToHidden, rightToHidden, hiddenToThird)
      )
    )
  }
}
