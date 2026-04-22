package crf.demo

import crf.inference.LoopyBP
import crf.model.*
import crf.tensor.*
import crf.variable.*

object DemoDiamondBP {

  private final case class Outputs(
                                    top: DiscreteVar,
                                    left: DiscreteVar,
                                    right: DiscreteVar,
                                    bottom: DiscreteVar
                                  )

  def main(args: Array[String]): Unit = {
    val labelDomain = StringDomain(IndexedSeq("red", "green", "blue"))
    val template = modelTemplate(labelDomain)

    val instance = template.instantiate(())
    val beliefs = new LoopyBP(maxIterations = 10).run(instance.model).marginals

    val predictedTop = decode(labelDomain, beliefs(instance.outputs.top))
    val predictedLeft = decode(labelDomain, beliefs(instance.outputs.left))
    val predictedRight = decode(labelDomain, beliefs(instance.outputs.right))
    val predictedBottom = decode(labelDomain, beliefs(instance.outputs.bottom))

    println(s"Backend: ${Backend.deviceName}")
    println(s"Diamond top: $predictedTop")
    println(s"Diamond left: $predictedLeft")
    println(s"Diamond right: $predictedRight")
    println(s"Diamond bottom: $predictedBottom")
  }

  private def modelTemplate(labelDomain: StringDomain): ModelTemplate[Unit, Outputs] = {
    val agreeTable = Parameters.fromTensor(
      Backend.tensorDouble(
        Seq(
           1.5, -0.7, -0.7,
          -0.7,  1.5, -0.7,
          -0.7, -0.7,  1.5
        ),
        Seq(3, 3)
      )
    )

    new ModelTemplate[Unit, Outputs]()({ builder =>
      Outputs(
        top = builder.discrete(labelDomain),
        left = builder.discrete(labelDomain),
        right = builder.discrete(labelDomain),
        bottom = builder.discrete(labelDomain)
      )
    }).withSubtemplates(
      new UnaryBPFactorTemplate[Outputs](
        outputs => Seq(
          (outputs.top, Backend.tensorDouble(Seq(2.0, -1.0, -1.0), Seq(3))),
          (outputs.left, Backend.tensorDouble(Seq(1.5, -0.5, -1.0), Seq(3))),
          (outputs.right, Backend.tensorDouble(Seq(1.2, -0.4, -0.8), Seq(3))),
          (outputs.bottom, Backend.tensorDouble(Seq(0.0, 0.0, 0.0), Seq(3)))
        )
      ),
      DiamondPairwiseBPFactorTemplate.shared(
        diamond = outputs => Diamond(outputs.top, outputs.left, outputs.right, outputs.bottom),
        table = agreeTable
      )
    )
  }

  private def decode(domain: StringDomain, belief: Tensor): String = {
    val index = Backend.itemLong(Backend.argmax(belief, axis = 0)).toInt
    domain.value(index)
  }
}
