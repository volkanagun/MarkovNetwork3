package crf.model
import crf.factor.*
import crf.tensor.*
import crf.variable.*

abstract class RepeatingFactorTemplate[-O, A](
                                               select: O => Iterable[A],
                                               override val parameters: Seq[ParameterTensor] = Seq.empty
                                             ) extends ModelSubtemplate[O] {
  protected def create(input: A): Factor

  final override def factors(outputs: O): Seq[Factor] =
    select(outputs).iterator.map(create).toSeq
}

abstract class SingleFactorTemplate[-O, A](
                                            select: O => A,
                                            override val parameters: Seq[ParameterTensor] = Seq.empty
                                          ) extends ModelSubtemplate[O] {
  protected def create(input: A): Factor

  final override def factors(outputs: O): Seq[Factor] =
    Seq(create(select(outputs)))
}

final class LabelEmbeddingFactorTemplate[O](
                                             select: O => Iterable[(DiscreteVar, EmbeddingVar, ParameterTensor)],
                                             parameters: Seq[ParameterTensor] = Seq.empty
                                           ) extends RepeatingFactorTemplate[O, (DiscreteVar, EmbeddingVar, ParameterTensor)](select, parameters) {
  override protected def create(input: (DiscreteVar, EmbeddingVar, ParameterTensor)): Factor = input match {
    case (label, embedding, projection) => new LabelEmbeddingFactor(label, embedding, projection)
  }
}

final class DenseTableFactorTemplate[O](
                                         select: O => Iterable[(Seq[DiscreteVar], ParameterTensor)],
                                         parameters: Seq[ParameterTensor] = Seq.empty
                                       ) extends RepeatingFactorTemplate[O, (Seq[DiscreteVar], ParameterTensor)](select, parameters) {
  override protected def create(input: (Seq[DiscreteVar], ParameterTensor)): Factor = input match {
    case (variables, table) => new DenseTableFactor(variables, table)
  }
}

final class HierarchicalTensorFactorTemplate[O](
                                                 select: O => Iterable[(DiscreteVar, DiscreteVar, DiscreteVar, EmbeddingVar, EmbeddingVar, EmbeddingVar, ParameterTensor, ParameterTensor, ParameterTensor)],
                                                 parameters: Seq[ParameterTensor] = Seq.empty
                                               ) extends RepeatingFactorTemplate[O, (DiscreteVar, DiscreteVar, DiscreteVar, EmbeddingVar, EmbeddingVar, EmbeddingVar, ParameterTensor, ParameterTensor, ParameterTensor)](select, parameters) {
  override protected def create(
                                 input: (DiscreteVar, DiscreteVar, DiscreteVar, EmbeddingVar, EmbeddingVar, EmbeddingVar, ParameterTensor, ParameterTensor, ParameterTensor)
                               ): Factor = input match {
    case (y1, y2, y3, e1, e2, e3, left, right, third) =>
      new HierarchicalTensorFactor(y1, y2, y3, e1, e2, e3, left, right, third)
  }
}

final class UnaryBPFactorTemplate[O](
                                      select: O => Iterable[(DiscreteVar, Tensor)],
                                      parameters: Seq[ParameterTensor] = Seq.empty
                                    ) extends RepeatingFactorTemplate[O, (DiscreteVar, Tensor)](select, parameters) {
  override protected def create(input: (DiscreteVar, Tensor)): Factor = input match {
    case (variable, scores) => new UnaryBPFactor(variable, scores)
  }
}

final class UnaryEmbeddingBPFactorTemplate[O](
                                               select: O => Iterable[(DiscreteVar, EmbeddingVar, ParameterTensor)],
                                               parameters: Seq[ParameterTensor] = Seq.empty
                                             ) extends RepeatingFactorTemplate[O, (DiscreteVar, EmbeddingVar, ParameterTensor)](select, parameters) {
  override protected def create(input: (DiscreteVar, EmbeddingVar, ParameterTensor)): Factor = input match {
    case (variable, embedding, projection) => new UnaryEmbeddingBPFactor(variable, embedding, projection)
  }
}

final class PairwiseBPFactorTemplate[O](
                                         select: O => Iterable[(DiscreteVar, DiscreteVar, Tensor)],
                                         parameters: Seq[ParameterTensor] = Seq.empty
                                       ) extends RepeatingFactorTemplate[O, (DiscreteVar, DiscreteVar, Tensor)](select, parameters) {
  override protected def create(input: (DiscreteVar, DiscreteVar, Tensor)): Factor = input match {
    case (left, right, table) => new PairwiseBPFactor(left, right, table)
  }
}

final class EmbeddingPairwiseBPFactorTemplate[O](
                                                  select: O => Iterable[(DiscreteVar, DiscreteVar, EmbeddingVar, ParameterTensor)],
                                                  parameters: Seq[ParameterTensor] = Seq.empty
                                                ) extends RepeatingFactorTemplate[O, (DiscreteVar, DiscreteVar, EmbeddingVar, ParameterTensor)](select, parameters) {
  override protected def create(input: (DiscreteVar, DiscreteVar, EmbeddingVar, ParameterTensor)): Factor = input match {
    case (left, right, embedding, projection) => new EmbeddingPairwiseBPFactor(left, right, embedding, projection)
  }
}

final class GeneralPairwiseBPFactorTemplate[O](
                                                select: O => Iterable[(Variable, Variable, ParameterTensor)],
                                                parameters: Seq[ParameterTensor] = Seq.empty
                                              ) extends RepeatingFactorTemplate[O, (Variable, Variable, ParameterTensor)](select, parameters) {
  override protected def create(input: (Variable, Variable, ParameterTensor)): Factor = input match {
    case (left, right, interaction) => new GeneralPairwiseBPFactor(left, right, interaction)
  }
}

final class TriplewiseBPFactorTemplate[O](
                                           select: O => Iterable[(Variable, Variable, Variable, ParameterTensor)],
                                           parameters: Seq[ParameterTensor] = Seq.empty
                                         ) extends RepeatingFactorTemplate[O, (Variable, Variable, Variable, ParameterTensor)](select, parameters) {
  override protected def create(input: (Variable, Variable, Variable, ParameterTensor)): Factor = input match {
    case (v1, v2, v3, interaction) => new TriplewiseBPFactor(v1, v2, v3, interaction)
  }
}

final class NeuralFactorTemplate[O](
                                     select: O => Iterable[(Seq[TensorVar], Variable, ParameterTensor, NeuralOutputMode)],
                                     parameters: Seq[ParameterTensor] = Seq.empty
                                   ) extends RepeatingFactorTemplate[O, (Seq[TensorVar], Variable, ParameterTensor, NeuralOutputMode)](select, parameters) {
  override protected def create(input: (Seq[TensorVar], Variable, ParameterTensor, NeuralOutputMode)): Factor = input match {
    case (inputs, output, weight, mode) => new NeuralFactor(inputs, output, weight, mode)
  }
}

final class LinearChainCRFFactorTemplate[O](
                                             select: O => Iterable[(SequenceLabelVar, Tensor, ParameterTensor)],
                                             parameters: Seq[ParameterTensor] = Seq.empty
                                           ) extends RepeatingFactorTemplate[O, (SequenceLabelVar, Tensor, ParameterTensor)](select, parameters) {
  override protected def create(input: (SequenceLabelVar, Tensor, ParameterTensor)): Factor = input match {
    case (variable, unaryPotentials, transition) => new LinearChainCRFFactor(variable, unaryPotentials, transition)
  }
}
