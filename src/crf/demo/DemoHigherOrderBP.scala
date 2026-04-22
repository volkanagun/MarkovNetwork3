package crf.demo

import crf.factor.*
import crf.inference.{LoopyBP, MeanField}
import crf.model.*
import crf.tensor.*
import crf.variable.*

object DemoHigherOrderBP {

  private final case class Outputs(y: DiscreteVar, x1: LearnableTensorVar, x2: LearnableTensorVar)

  def main(args: Array[String]): Unit = {
    val labelDomain = StringDomain(IndexedSeq("neg", "neu", "pos"))
    val template = modelTemplate(labelDomain)

    val instance = template.instantiate(())
    val inference = new LoopyBP(maxIterations = 8)
    val result = inference.run(instance.model)
    val meanField = new MeanField(maxIterations = 8, damping = 0.1, tolerance = 1e-5)
    val meanFieldResult = meanField.run(instance.model)

    val yBelief = result.marginals(instance.outputs.y)
    val x1Belief = result.marginals(instance.outputs.x1)
    val x2Belief = result.marginals(instance.outputs.x2)
    val yIndex = Backend.itemLong(Backend.argmax(yBelief, axis = 0)).toInt
    val meanFieldBelief = meanFieldResult.marginals(instance.outputs.y)
    val meanFieldIndex = Backend.itemLong(Backend.argmax(meanFieldBelief, axis = 0)).toInt

    println(s"Backend: ${Backend.deviceName}")
    println(s"LoopyBP predicted label index: $yIndex")
    println(s"LoopyBP predicted label value: ${labelDomain.value(yIndex)}")
    println(s"MeanField predicted label index: $meanFieldIndex")
    println(s"MeanField predicted label value: ${labelDomain.value(meanFieldIndex)}")
    println(s"Label belief shape: ${yBelief.shape.mkString("[", ", ", "]")}")
    println(s"x1 belief shape: ${x1Belief.shape.mkString("[", ", ", "]")}")
    println(s"x2 belief shape: ${x2Belief.shape.mkString("[", ", ", "]")}")
    println(s"x1 belief values: ${Backend.toDoubleSeq(x1Belief).map(v => f"$v%.4f").mkString("[", ", ", "]")}")
    println(s"x2 belief values: ${Backend.toDoubleSeq(x2Belief).map(v => f"$v%.4f").mkString("[", ", ", "]")}")
  }

  private def modelTemplate(labelDomain: StringDomain): ModelTemplate[Unit, Outputs] = {
    val x1State = LearnableTensorStateTemplate.fromTensor[Outputs](
      Backend.tensorDouble(Seq(0.9, 0.1), Seq(2))
    )
    val x2State = LearnableTensorStateTemplate.fromTensor[Outputs](
      Backend.tensorDouble(Seq(0.2, 0.8, 0.4), Seq(3))
    )

    val unaryTemplate = new UnaryBPFactorTemplate[Outputs](
      outputs => Seq((outputs.y, Backend.tensorDouble(Seq(0.1, 0.2, -0.1), Seq(3))))
    )

    val labelTensorInteraction =
      Parameters.fromTensor(
        Backend.tensorDouble(
          Seq(
            1.2, -0.4,
            0.2,  0.1,
           -0.8,  0.9
          ),
          Seq(3, 2)
        )
      )

    val tensorTensorInteraction =
      Parameters.fromTensor(
        Backend.tensorDouble(
          Seq(
            0.8, -0.2, 0.3,
           -0.1,  0.7, 0.5
          ),
          Seq(2, 3)
        )
      )

    val tripleInteraction =
      Parameters.fromTensor(
        Backend.tensorDouble(
          Seq(
             0.4, -0.2,  0.1,   0.0,  0.3, -0.4,
             0.2,  0.1, -0.3,  -0.2,  0.5,  0.2,
            -0.5,  0.4,  0.6,   0.3, -0.1,  0.7
          ),
          Seq(3, 2, 3)
        )
      )

    new ModelTemplate[Unit, Outputs]()({ builder =>
      Outputs(
        y = builder.discrete(labelDomain),
        x1 = builder.learnableTensor(x1State),
        x2 = builder.learnableTensor(x2State)
      )
    }).withSubtemplates(
      x1State,
      x2State,
      unaryTemplate,
      new SingleGeneralPairwiseBPFactorTemplate(_.y, _.x1, labelTensorInteraction),
      new SingleGeneralPairwiseBPFactorTemplate(_.x1, _.x2, tensorTensorInteraction),
      new SingleTriplewiseBPFactorTemplate(_.y, _.x1, _.x2, tripleInteraction)
    )
  }
}
