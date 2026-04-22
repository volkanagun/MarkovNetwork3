package crf.demo
import crf.model.*
import crf.variable.*
import crf.factor.*
import crf.inference.*
import crf.tensor.{Backend, Tensor}

object Demo {

  def main(args: Array[String]): Unit = {

    val model = new FactorGraphModel

    val x = DiscreteIndexVar(1L, IndexDomain(5))

    model.addVariable(x)

    val factor = new ScalarFactor with TensorFactor {
      override def variables = Seq(x)

      override def energy(state: Map[Variable, Any]) = 0.0

      override def tensorEnergy(state: Map[Variable, Tensor]) =
        Backend.ones(Seq(1))
    }

    model.addFactor(factor)

    val inf = new MeanField
    val result = inf.run(model)

    println(result.marginals)
  }
}
