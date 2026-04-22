package crf.demo

import crf.inference.LoopyBP
import crf.model.*
import crf.tensor.*
import crf.variable.*

import scala.util.Random

object DemoHierarchicalBP {

  private final case class SyntheticExample(tokens: Seq[Int], labels: Seq[Int], hidden: Int)
  private final case class Outputs(
                                    labels: Seq[DiscreteVar],
                                    hidden: DiscreteVar,
                                    embeddings: Seq[LookupVar]
                                  )

  def main(args: Array[String]): Unit = {
    val random = new Random(19L)

    val numLabels = 3
    val hiddenStates = 4
    val vocabSize = 9
    val embeddingDim = 8
    val datasetSize = 20

    val template = modelTemplate(
      vocabSize = vocabSize,
      embeddingDim = embeddingDim,
      numLabels = numLabels,
      hiddenStates = hiddenStates
    )

    val data = Vector.fill(datasetSize)(sampleExample(random, numLabels, hiddenStates))
    val inference = new LoopyBP(maxIterations = 12)

    val accuracy = data.zipWithIndex.map { case (example, idx) =>
      val instance = template.instantiateWithId(example, idx.toLong)
      val beliefs = inference.run(instance.model).marginals
      val predicted = instance.outputs.labels.map(v => Backend.itemLong(Backend.argmax(beliefs(v), axis = 0)).toInt)
      predicted.zip(example.labels).count { case (p, g) => p == g } / example.labels.size.toDouble
    }.sum / data.size

    println(s"Backend: ${Backend.deviceName}")
    println(f"Hierarchical loopy-BP accuracy: ${accuracy * 100.0}%.2f%%")
    println(
      "Interaction design: y1 and y2 both send messages into a latent interaction variable h12, " +
        "and h12 then interacts with y3 through a separate pairwise factor."
    )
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
      new LookupTensorStateTemplate[Outputs](
        Parameters.fromTensor(makeTokenEmbeddings(vocabSize, numLabels, embeddingDim)),
        TensorDomain(Seq(embeddingDim))
      )
    val unary1 = Parameters.fromTensor(makeUnaryProjection(numLabels, embeddingDim, 2.5))
    val unary2 = Parameters.fromTensor(makeUnaryProjection(numLabels, embeddingDim, 2.5))
    val unary3 = Parameters.fromTensor(makeUnaryProjection(numLabels, embeddingDim, 2.5))
    val leftToHidden = Parameters.fromTensor(makeLeftToHidden(numLabels, hiddenStates, embeddingDim))
    val rightToHidden = Parameters.fromTensor(makeRightToHidden(numLabels, hiddenStates, embeddingDim))
    val hiddenToThird = Parameters.fromTensor(makeHiddenToThird(numLabels, hiddenStates, embeddingDim))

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

  private def makeTokenEmbeddings(vocabSize: Int, numLabels: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until vocabSize).flatMap { token =>
        val labelHint = token % numLabels
        (0 until embeddingDim).map(dim => if (dim == labelHint) 1.0 else 0.0)
      }
    Backend.tensorDouble(values, Seq(vocabSize, embeddingDim))
  }

  private def makeUnaryProjection(numLabels: Int, embeddingDim: Int, strength: Double): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).map { label =>
          if (dim == label) strength else -0.5
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels))
  }

  private def makeLeftToHidden(numLabels: Int, hiddenStates: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).flatMap { label =>
          (0 until hiddenStates).map { hidden =>
            if (dim == label && label == hidden % numLabels) 2.0 else -1.0
          }
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels, hiddenStates))
  }

  private def makeRightToHidden(numLabels: Int, hiddenStates: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until numLabels).flatMap { label =>
          (0 until hiddenStates).map { hidden =>
            val expected = (hidden + 1) % numLabels
            if (dim == label && label == expected) 2.0 else -1.0
          }
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, numLabels, hiddenStates))
  }

  private def makeHiddenToThird(numLabels: Int, hiddenStates: Int, embeddingDim: Int): Tensor = {
    val values =
      (0 until embeddingDim).flatMap { dim =>
        (0 until hiddenStates).flatMap { hidden =>
          (0 until numLabels).map { label =>
            val y1 = hidden % numLabels
            val y2 = (hidden + 1) % numLabels
            val expected = (y1 + y2) % numLabels
            if (dim == expected && label == expected) 2.0 else -1.0
          }
        }
      }
    Backend.tensorDouble(values, Seq(embeddingDim, hiddenStates, numLabels))
  }
}
