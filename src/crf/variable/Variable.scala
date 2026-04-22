package crf.variable

import crf.tensor.*

trait Variable {
  type Value
  def id: Long
  def domain: Domain[Value]
}

trait DiscreteVar extends Variable {
  override type Value = Int
  def valueSpace: IndexedDomain[?]
  override final def domain: Domain[Int] = IndexDomain(valueSpace.size)

  final def domainSize: Int = valueSpace.size
  final def domainValue(index: Int): Any = valueSpace.value(index)
}

trait TensorVar extends Variable {
  override type Value = Tensor
  override def domain: TensorValueDomain

  final def shape: Seq[Int] = domain.shape
}

trait LookupTensorVar extends TensorVar {
  def lookupIndex: Int
  def source: ParameterTensor
  def currentValue: Tensor
}

trait EmbeddingVar extends LookupTensorVar {
  final def currentEmbedding: Tensor = currentValue
  final def parameters: Seq[ParameterTensor] = Seq(source)
}

final case class DiscreteIndexVar(
                                   id: Long,
                                   valueSpace: IndexedDomain[?]
                                 ) extends DiscreteVar

case class SequenceLabelVar(
                             id: Long,
                             batchSize: Int,
                             length: Int,
                             numLabels: Int
                           ) extends DiscreteVar {
  override val valueSpace: IndexedDomain[Int] = IndexDomain(numLabels)
}

final case class LearnableTensorVar(
                                     id: Long,
                                     parameter: ParameterTensor,
                                     domain: ParameterTensorDomain
                                   ) extends TensorVar {
  def value: Tensor = parameter.value
  def parameters: Seq[ParameterTensor] = Seq(parameter)
}

object LearnableTensorVar {
  def apply(id: Long, parameter: ParameterTensor): LearnableTensorVar =
    new LearnableTensorVar(id, parameter, ParameterTensorDomain(parameter.value.shape))
}

final case class LookupVar(
                            id: Long,
                            lookupIndex: Int,
                            source: ParameterTensor,
                            domain: TensorDomain
                          ) extends EmbeddingVar {
  override def currentValue: Tensor =
    Backend.squeeze(
      Backend.indexSelect(source.value, axis = 0, index = Backend.tensorLong(Seq(lookupIndex), Seq(1))),
      axis = 0
    )
}

final case class ObservedTensorVar(
                                    id: Long,
                                    currentValue: Tensor,
                                    domain: TensorDomain
                                  ) extends TensorVar

type LookupEmbeddingVar = LookupVar

object TensorVarValue {
  def currentValue(variable: TensorVar): Tensor =
    variable match {
      case embedding: EmbeddingVar       => embedding.currentValue
      case learnable: LearnableTensorVar => learnable.value
      case observed: ObservedTensorVar   => observed.currentValue
      case other =>
        throw new IllegalArgumentException(
          s"Tensor variable ${other.id} of type ${other.getClass.getName} does not expose a current value"
        )
    }
}
