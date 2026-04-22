package crf.demo

import crf.factor.*
import crf.inference.LoopyBP
import crf.model.FactorGraphModel
import crf.tensor.*
import crf.variable.*

object DemoHigherOrderBP {

  def main(args: Array[String]): Unit = {
    val labelDomain = StringDomain(IndexedSeq("neg", "neu", "pos"))

    val y = DiscreteIndexVar(1L, labelDomain)
    val x1 = LearnableTensorVar(2L, Parameters.fromTensor(Backend.tensorDouble(Seq(0.9, 0.1), Seq(2))))
    val x2 = LearnableTensorVar(3L, Parameters.fromTensor(Backend.tensorDouble(Seq(0.2, 0.8, 0.4), Seq(3))))

    val yx1 = Parameters.fromTensor(
      Backend.tensorDouble(
        Seq(
          1.2, -0.4,
          0.2,  0.1,
         -0.8,  0.9
        ),
        Seq(3, 2)
      )
    )

    val x1x2 = Parameters.fromTensor(
      Backend.tensorDouble(
        Seq(
          0.8, -0.2, 0.3,
         -0.1,  0.7, 0.5
        ),
        Seq(2, 3)
      )
    )

    val yx1x2 = Parameters.fromTensor(
      Backend.tensorDouble(
        Seq(
           0.4, -0.2,  0.1,   0.0,  0.3, -0.4,
           0.2,  0.1, -0.3,  -0.2,  0.5,  0.2,
          -0.5,  0.4,  0.6,   0.3, -0.1,  0.7
        ),
        Seq(3, 2, 3)
      )
    )

    val model = new FactorGraphModel
    Seq(x1.parameter, x2.parameter, yx1, x1x2, yx1x2).foreach(model.addParameter)
    Seq(y, x1, x2).foreach(model.addVariable)

    model.addFactor(new UnaryBPFactor(y, Backend.tensorDouble(Seq(0.1, 0.2, -0.1), Seq(3))))
    model.addFactor(new GeneralPairwiseBPFactor(y, x1, yx1))
    model.addFactor(new GeneralPairwiseBPFactor(x1, x2, x1x2))
    model.addFactor(new TriplewiseBPFactor(y, x1, x2, yx1x2))

    val inference = new LoopyBP(maxIterations = 8)
    val result = inference.run(model)

    val yBelief = result.marginals(y)
    val x1Belief = result.marginals(x1)
    val x2Belief = result.marginals(x2)
    val yIndex = Backend.itemLong(Backend.argmax(yBelief, axis = 0)).toInt

    println(s"Backend: ${Backend.deviceName}")
    println(s"Predicted label index: $yIndex")
    println(s"Predicted label value: ${labelDomain.value(yIndex)}")
    println(s"Label belief shape: ${yBelief.shape.mkString("[", ", ", "]")}")
    println(s"x1 belief shape: ${x1Belief.shape.mkString("[", ", ", "]")}")
    println(s"x2 belief shape: ${x2Belief.shape.mkString("[", ", ", "]")}")
    println(s"x1 belief values: ${Backend.toDoubleSeq(x1Belief).map(v => f"$v%.4f").mkString("[", ", ", "]")}")
    println(s"x2 belief values: ${Backend.toDoubleSeq(x2Belief).map(v => f"$v%.4f").mkString("[", ", ", "]")}")
  }
}
