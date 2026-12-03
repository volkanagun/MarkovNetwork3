package crf.model

import crf.factor.*
import crf.tensor.*
import crf.train.*
import crf.variable.*

trait InteractionTemplate[-O] {
  def factors(outputs: O): Seq[Factor]
}

trait ModelSubtemplate[-O] extends InteractionTemplate[O] {
  def parameters: Seq[ParameterTensor] = Seq.empty
}

object InteractionTemplate {
  def one[O, A](select: O => A)(build: A => Factor): InteractionTemplate[O] =
    (outputs: O) => Seq(build(select(outputs)))

  def each[O, A](select: O => Iterable[A])(build: A => Factor): InteractionTemplate[O] =
    (outputs: O) => select(outputs).iterator.map(build).toSeq

  def eachPair[O, A, B](select: O => Iterable[(A, B)])(build: (A, B) => Factor): InteractionTemplate[O] =
    each(select) { case (a, b) => build(a, b) }

  def eachTriple[O, A, B, C](select: O => Iterable[(A, B, C)])(build: (A, B, C) => Factor): InteractionTemplate[O] =
    each(select) { case (a, b, c) => build(a, b, c) }
}

final case class ModelInstance[+O](
                                     model: FactorGraphModel,
                                     outputs: O,
                                     instanceId: Long
                                   )

final class InstanceBuilder[E] private[model] (
                                                val example: E,
                                                val model: FactorGraphModel,
                                                val instanceId: Long
                                              ) {
  private var nextOffset = 1L

  private def freshId(): Long = {
    val id = instanceId * 1000L + nextOffset
    nextOffset += 1L
    id
  }

  def addVariable[V <: Variable](variable: V): V = {
    model.addVariable(variable)
    variable
  }

  def addFactor[F <: Factor](factor: F): F = {
    model.addFactor(factor)
    factor
  }

  def addFactors(factors: Iterable[Factor]): Unit =
    factors.foreach(model.addFactor)

  def discrete(size: Int): DiscreteVar =
    addVariable(DiscreteIndexVar(freshId(), IndexDomain(size)))

  def discrete(domain: IndexedDomain[?]): DiscreteVar =
    addVariable(DiscreteIndexVar(freshId(), domain))

  def discreteSeq(length: Int, size: Int): Seq[DiscreteVar] =
    Vector.fill(length)(discrete(size))

  def discreteSeq(length: Int, domain: IndexedDomain[?]): Seq[DiscreteVar] =
    Vector.fill(length)(discrete(domain))

  def sequenceLabel(batchSize: Int, length: Int, numLabels: Int): SequenceLabelVar =
    addVariable(SequenceLabelVar(freshId(), batchSize, length, numLabels))

  def lookup(index: Int, source: ParameterTensor, domain: TensorDomain): LookupVar =
    addVariable(LookupVar(freshId(), index, source, domain))

  def lookup(index: Int, state: LookupTensorStateTemplate[?]): LookupVar =
    lookup(index, state.source, state.domain)

  def lookupSeq(indices: Seq[Int], source: ParameterTensor, domain: TensorDomain): Seq[LookupVar] =
    indices.map(index => lookup(index, source, domain))

  def lookupSeq(indices: Seq[Int], state: LookupTensorStateTemplate[?]): Seq[LookupVar] =
    indices.map(index => lookup(index, state))

  def observedTensor(value: Tensor, domain: TensorDomain): ObservedTensorVar =
    addVariable(ObservedTensorVar(freshId(), value, domain))

  def learnableTensor(parameter: ParameterTensor): LearnableTensorVar =
    addVariable(LearnableTensorVar(freshId(), parameter))

  def learnableTensor(state: LearnableTensorStateTemplate[?]): LearnableTensorVar =
    learnableTensor(state.parameter)
}

final class ModelTemplate[E, O](
                                 subtemplates: Seq[ModelSubtemplate[O]] = Seq.empty
                               )(
                                 build: InstanceBuilder[E] => O
                               ) {

  private val nextInstanceId = new java.util.concurrent.atomic.AtomicLong(0L)
  private val sharedParameters = collectParameters(subtemplates)

  val sharedModel: FactorGraphModel = {
    val model = new FactorGraphModel
    sharedParameters.foreach(model.addParameter)
    model
  }

  def instantiate(example: E): ModelInstance[O] =
    instantiateWithId(example, nextId())

  def instantiateWithId(example: E, instanceId: Long): ModelInstance[O] = {
    val model = new FactorGraphModel
    sharedParameters.foreach(model.addParameter)
    val builder = new InstanceBuilder(example, model, instanceId)
    val outputs = build(builder)
    subtemplates.foreach(template => builder.addFactors(template.factors(outputs)))
    ModelInstance(model, outputs, instanceId)
  }

  def withInteractions(templates: InteractionTemplate[O]*): ModelTemplate[E, O] =
    withSubtemplates(templates.map(InteractionOnlySubtemplate(_))*)

  def withSubtemplates(templates: ModelSubtemplate[O]*): ModelTemplate[E, O] =
    new ModelTemplate(subtemplates ++ templates)(build)

  def supervisedInferenceExample(
                                  example: E
                                )(
                                  discreteTargetFn: (E, O) => Map[DiscreteVar, Int]
                                ): SupervisedInferenceExample = {
    val instance = instantiate(example)
    SupervisedInferenceExample(instance.model, discreteTargetFn(example, instance.outputs))
  }

  def supervisedInferenceExampleWithId(
                                        example: E,
                                        instanceId: Long
                                      )(
                                        discreteTargetFn: (E, O) => Map[DiscreteVar, Int]
                                      ): SupervisedInferenceExample = {
    val instance = instantiateWithId(example, instanceId)
    SupervisedInferenceExample(instance.model, discreteTargetFn(example, instance.outputs))
  }

  def supervisedNeuralExample(
                               example: E
                             )(
                               targetFn: (E, O) => SupervisedNeuralExample
                             ): SupervisedNeuralExample = {
    val instance = instantiate(example)
    targetFn(example, instance.outputs).copy(model = instance.model)
  }

  def supervisedNeuralExampleWithId(
                                      example: E,
                                      instanceId: Long
                                    )(
                                      targetFn: (E, O) => SupervisedNeuralExample
                                    ): SupervisedNeuralExample = {
    val instance = instantiateWithId(example, instanceId)
    targetFn(example, instance.outputs).copy(model = instance.model)
  }

  def semiSupervisedBPExample(
                               example: E
                             )(
                               discreteTargetFn: (E, O) => (Map[DiscreteVar, Int], Seq[DiscreteVar])
                             ): SemiSupervisedBPExample = {
    val instance = instantiate(example)
    val (discreteTargets, unlabeledDiscreteVariables) = discreteTargetFn(example, instance.outputs)
    SemiSupervisedBPExample(instance.model, discreteTargets, unlabeledDiscreteVariables)
  }

  private def nextId(): Long =
    nextInstanceId.getAndIncrement()

  private def collectParameters(templates: Seq[ModelSubtemplate[O]]): Seq[ParameterTensor] = {
    val collected = scala.collection.mutable.ArrayBuffer.empty[ParameterTensor]
    templates.iterator.flatMap(_.parameters).foreach { parameter =>
      if (!collected.exists(_ eq parameter)) {
        collected += parameter
      }
    }
    collected.toSeq
  }
}

private final class InteractionOnlySubtemplate[-O](
                                                    underlying: InteractionTemplate[O]
                                                  ) extends ModelSubtemplate[O] {
  override def factors(outputs: O): Seq[Factor] =
    underlying.factors(outputs)
}
