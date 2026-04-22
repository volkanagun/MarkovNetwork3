package crf.demo

import crf.factor.*
import crf.inference.*
import crf.model.*
import crf.tensor.{Backend, Tensor}
import crf.variable.*

object Demo {

  def main(args: Array[String]): Unit = {
    val template =
      new ModelTemplate[Unit, DiscreteVar]()({ builder =>
        builder.discrete(IndexDomain(5))
      }).withSubtemplates(
        new SingleFactorTemplate[DiscreteVar, DiscreteVar](identity) {
          override protected def create(x: DiscreteVar): Factor =
            new ScalarFactor with TensorFactor {
              override def variables: Seq[Variable] = Seq(x)
              override def energy(state: Map[Variable, Any]): Double = 0.0
              override def tensorEnergy(state: Map[Variable, Tensor]): Tensor =
                Backend.ones(Seq(1))
            }
        }
      )

    val instance = template.instantiate(())
    val inf = new MeanField
    val result = inf.run(instance.model)

    println(result.marginals)
  }
}
