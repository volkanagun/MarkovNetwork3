package crf.model

import crf.factor.Factor
import crf.tensor.*
import crf.variable.TensorDomain

abstract class StateSubtemplate[-O](
                                     override val parameters: Seq[ParameterTensor] = Seq.empty
                                   ) extends ModelSubtemplate[O] {
  final override def factors(outputs: O): Seq[Factor] = Seq.empty
}

final class LearnableTensorStateTemplate[-O](
                                              val parameter: ParameterTensor
                                            ) extends StateSubtemplate[O](Seq(parameter))

object LearnableTensorStateTemplate {
  def fromTensor[O](tensor: Tensor): LearnableTensorStateTemplate[O] =
    new LearnableTensorStateTemplate[O](Parameters.fromTensor(tensor))

  def randn[O](shape: Seq[Int], scale: Double = 0.1): LearnableTensorStateTemplate[O] =
    new LearnableTensorStateTemplate[O](Parameters.randn(shape, scale))
}

final class ParameterBundleSubtemplate[-O](
                                            override val parameters: Seq[ParameterTensor]
                                          ) extends StateSubtemplate[O](parameters)

final class LookupTensorStateTemplate[-O](
                                           val source: ParameterTensor,
                                           val domain: TensorDomain
                                         ) extends StateSubtemplate[O](Seq(source))

object LookupTensorStateTemplate {
  def fromTensor[O](tensor: Tensor, itemShape: Seq[Int]): LookupTensorStateTemplate[O] =
    new LookupTensorStateTemplate[O](Parameters.fromTensor(tensor), TensorDomain(itemShape))

  def randn[O](lookupSize: Int, itemShape: Seq[Int], scale: Double = 0.1): LookupTensorStateTemplate[O] =
    new LookupTensorStateTemplate[O](Parameters.randn(lookupSize +: itemShape, scale), TensorDomain(itemShape))
}
