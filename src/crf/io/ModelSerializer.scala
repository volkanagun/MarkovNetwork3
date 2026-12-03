package crf.io

import crf.factor.*
import crf.model.*
import crf.tensor.*
import crf.variable.*

import java.io.{FileInputStream, FileOutputStream, ObjectInputStream, ObjectOutputStream, ObjectStreamClass}
import java.util.zip.{GZIPInputStream, GZIPOutputStream}

trait ModelSerializer {
  def save(model: FactorGraphModel, path: String): Unit
  def load(path: String): FactorGraphModel
}

object BinaryModelSerializer extends ModelSerializer {
  private val formatVersion = 1

  override def save(model: FactorGraphModel, path: String): Unit = {
    val stream = new FileOutputStream(path)
    try stream.write(saveToBytes(model))
    finally stream.close()
  }

  def saveToBytes(model: FactorGraphModel): Array[Byte] = {
    val payload = toPayload(model)
    val buffer = new java.io.ByteArrayOutputStream()
    val stream = new ObjectOutputStream(new GZIPOutputStream(buffer))
    try stream.writeObject(payload)
    finally stream.close()
    buffer.toByteArray
  }

  override def load(path: String): FactorGraphModel = {
    val stream = new FileInputStream(path)
    try loadFromBytes(stream.readAllBytes())
    finally stream.close()
  }

  def loadFromBytes(bytes: Array[Byte]): FactorGraphModel = {
    val buffer = new java.io.ByteArrayInputStream(bytes)
    val stream = new ObjectInputStream(new GZIPInputStream(buffer)) {
      // Model payload classes may be loaded by an Ignite deployment unit.
      override protected def resolveClass(desc: ObjectStreamClass): Class[?] = {
        try Class.forName(desc.getName, false, BinaryModelSerializer.getClass.getClassLoader)
        catch {
          case _: ClassNotFoundException => super.resolveClass(desc)
        }
      }
    }
    try {
      stream.readObject() match {
        case payload: SerializedModel if payload.version == formatVersion => fromPayload(payload)
        case payload: SerializedModel =>
          throw new IllegalArgumentException(
            s"Unsupported model format version ${payload.version}, expected $formatVersion"
          )
        case other =>
          throw new IllegalArgumentException(
            s"Unexpected serialized payload type ${other.getClass.getName}"
          )
      }
    } finally stream.close()
  }

  private def toPayload(model: FactorGraphModel): SerializedModel = {
    val parameterIndex = model.parameters.zipWithIndex.toMap
    val parameters = model.parameters.map(parameterPayload)
    val variables = model.variables.map(variablePayload(_, parameterIndex))
    val factors = model.factors.map(factorPayload(_, parameterIndex))
    SerializedModel(formatVersion, parameters, variables, factors)
  }

  private def fromPayload(payload: SerializedModel): FactorGraphModel = {
    val model = new FactorGraphModel
    val parameters = payload.parameters.map(restoreParameter)
    parameters.foreach(model.addParameter)

    val variables = payload.variables.map(restoreVariable(_, parameters)).map(v => v.id -> v).toMap
    variables.values.toSeq.sortBy(_.id).foreach(model.addVariable)

    payload.factors
      .map(restoreFactor(_, variables, parameters))
      .foreach(model.addFactor)

    model
  }

  private def parameterPayload(parameter: ParameterTensor): TensorPayload = {
    val value = parameter.value
    TensorPayload(value.shape, Backend.toDoubleSeq(value))
  }

  private def restoreParameter(payload: TensorPayload): ParameterTensor =
    Parameters.fromTensor(Backend.tensorDouble(payload.values, payload.shape))

  private def variablePayload(
                               variable: Variable,
                               parameterIndex: Map[ParameterTensor, Int]
                             ): VariablePayload =
    variable match {
      case v: DiscreteIndexVar =>
        DiscreteIndexVarPayload(v.id, domainPayload(v.valueSpace))

      case v: SequenceLabelVar =>
        SequenceLabelVarPayload(v.id, v.batchSize, v.length, v.numLabels)

      case v: LearnableTensorVar =>
        LearnableTensorVarPayload(v.id, parameterIndex(v.parameter), domainPayload(v.domain))

      case v: LookupVar =>
        LookupVarPayload(v.id, v.lookupIndex, parameterIndex(v.source), domainPayload(v.domain))

      case v: ObservedTensorVar =>
        ObservedTensorVarPayload(v.id, tensorPayload(v.currentValue), domainPayload(v.domain))

      case other =>
        throw new IllegalArgumentException(
          s"Unsupported variable type for serialization: ${other.getClass.getName}"
        )
    }

  private def restoreVariable(
                               payload: VariablePayload,
                               parameters: Seq[ParameterTensor]
                             ): Variable =
    payload match {
      case DiscreteIndexVarPayload(id, domain) =>
        DiscreteIndexVar(id, restoreIndexedDomain(domain))

      case SequenceLabelVarPayload(id, batchSize, length, numLabels) =>
        SequenceLabelVar(id, batchSize, length, numLabels)

      case LearnableTensorVarPayload(id, parameterRef, domain) =>
        LearnableTensorVar(id, parameters(parameterRef), restoreParameterTensorDomain(domain))

      case LookupVarPayload(id, lookupIndex, parameterRef, domain) =>
        LookupVar(id, lookupIndex, parameters(parameterRef), restoreTensorDomain(domain))

      case ObservedTensorVarPayload(id, value, domain) =>
        ObservedTensorVar(id, restoreTensor(value), restoreTensorDomain(domain))
    }

  private def factorPayload(
                             factor: Factor,
                             parameterIndex: Map[ParameterTensor, Int]
                           ): FactorPayload =
    factor match {
      case f: DenseTableFactor =>
        DenseTableFactorPayload(f.discreteVariables.map(_.id), parameterIndex(f.table))

      case f: LabelEmbeddingFactor =>
        LabelEmbeddingFactorPayload(f.label.id, f.embeddingVar.id, parameterIndex(f.projection))

      case f: HierarchicalTensorFactor =>
        HierarchicalTensorFactorPayload(
          f.y1.id,
          f.y2.id,
          f.y3.id,
          f.e1.id,
          f.e2.id,
          f.e3.id,
          parameterIndex(f.leftProjection),
          parameterIndex(f.rightProjection),
          parameterIndex(f.thirdProjection)
        )

      case f: PairwiseBPFactor =>
        PairwiseBPFactorPayload(f.v1.id, f.v2.id, TensorPayload(f.table.shape, Backend.toDoubleSeq(f.table)))

      case f: UnaryBPFactor =>
        UnaryBPFactorPayload(f.variable.id, TensorPayload(f.scores.shape, Backend.toDoubleSeq(f.scores)))

      case f: UnaryEmbeddingBPFactor =>
        UnaryEmbeddingBPFactorPayload(f.variable.id, f.embeddingVar.id, parameterIndex(f.projection))

      case f: EmbeddingPairwiseBPFactor =>
        EmbeddingPairwiseBPFactorPayload(f.v1.id, f.v2.id, f.embeddingVar.id, parameterIndex(f.projection))

      case f: GeneralPairwiseBPFactor =>
        GeneralPairwiseBPFactorPayload(f.v1.id, f.v2.id, parameterIndex(f.interaction))

      case f: TriplewiseBPFactor =>
        TriplewiseBPFactorPayload(f.v1.id, f.v2.id, f.v3.id, parameterIndex(f.interaction))

      case f: NeuralFactor =>
        NeuralFactorPayload(
          f.inputVariables.map(_.id),
          f.outputVariable.id,
          parameterIndex(f.weight),
          outputModePayload(f.outputMode)
        )

      case f: GloveFactor =>
        GloveFactorPayload(f.word.id, f.context.id, f.wordBias.id, f.contextBias.id,
          f.outputVariable.id, f.lossWeight)

      case f: LinearChainCRFFactor =>
        LinearChainCRFFactorPayload(
          f.variable.id,
          tensorPayload(f.unaryPotentials),
          parameterIndex(f.transition)
        )

      case other =>
        throw new IllegalArgumentException(
          s"Unsupported factor type for serialization: ${other.getClass.getName}"
        )
    }

  private def restoreFactor(
                             payload: FactorPayload,
                             variables: Map[Long, Variable],
                             parameters: Seq[ParameterTensor]
                           ): Factor =
    payload match {
      case DenseTableFactorPayload(variableIds, parameterRef) =>
        new DenseTableFactor(variableIds.map(id => variables(id).asInstanceOf[DiscreteVar]), parameters(parameterRef))

      case LabelEmbeddingFactorPayload(labelId, embeddingId, parameterRef) =>
        new LabelEmbeddingFactor(
          variables(labelId).asInstanceOf[DiscreteVar],
          variables(embeddingId).asInstanceOf[EmbeddingVar],
          parameters(parameterRef)
        )

      case HierarchicalTensorFactorPayload(y1, y2, y3, e1, e2, e3, left, right, third) =>
        new HierarchicalTensorFactor(
          variables(y1).asInstanceOf[DiscreteVar],
          variables(y2).asInstanceOf[DiscreteVar],
          variables(y3).asInstanceOf[DiscreteVar],
          variables(e1).asInstanceOf[EmbeddingVar],
          variables(e2).asInstanceOf[EmbeddingVar],
          variables(e3).asInstanceOf[EmbeddingVar],
          parameters(left),
          parameters(right),
          parameters(third)
        )

      case PairwiseBPFactorPayload(v1, v2, table) =>
        new PairwiseBPFactor(
          variables(v1).asInstanceOf[DiscreteVar],
          variables(v2).asInstanceOf[DiscreteVar],
          restoreTensor(table)
        )

      case UnaryBPFactorPayload(variableId, scores) =>
        new UnaryBPFactor(
          variables(variableId).asInstanceOf[DiscreteVar],
          restoreTensor(scores)
        )

      case UnaryEmbeddingBPFactorPayload(variableId, embeddingId, parameterRef) =>
        new UnaryEmbeddingBPFactor(
          variables(variableId).asInstanceOf[DiscreteVar],
          variables(embeddingId).asInstanceOf[EmbeddingVar],
          parameters(parameterRef)
        )

      case EmbeddingPairwiseBPFactorPayload(v1, v2, embeddingId, parameterRef) =>
        new EmbeddingPairwiseBPFactor(
          variables(v1).asInstanceOf[DiscreteVar],
          variables(v2).asInstanceOf[DiscreteVar],
          variables(embeddingId).asInstanceOf[EmbeddingVar],
          parameters(parameterRef)
        )

      case GeneralPairwiseBPFactorPayload(v1, v2, parameterRef) =>
        new GeneralPairwiseBPFactor(
          variables(v1),
          variables(v2),
          parameters(parameterRef)
        )

      case TriplewiseBPFactorPayload(v1, v2, v3, parameterRef) =>
        new TriplewiseBPFactor(
          variables(v1),
          variables(v2),
          variables(v3),
          parameters(parameterRef)
        )

      case NeuralFactorPayload(inputIds, outputId, parameterRef, mode) =>
        new NeuralFactor(
          inputIds.map(id => variables(id).asInstanceOf[TensorVar]),
          variables(outputId),
          parameters(parameterRef),
          restoreOutputMode(mode)
        )

      case GloveFactorPayload(wordId, contextId, wordBiasId, contextBiasId, outputId, lossWeight) =>
        new GloveFactor(
          variables(wordId).asInstanceOf[LookupVar],
          variables(contextId).asInstanceOf[LookupVar],
          variables(wordBiasId).asInstanceOf[LookupVar],
          variables(contextBiasId).asInstanceOf[LookupVar],
          variables(outputId).asInstanceOf[TensorVar],
          lossWeight
        )

      case LinearChainCRFFactorPayload(variableId, unary, transitionRef) =>
        new LinearChainCRFFactor(
          variables(variableId).asInstanceOf[SequenceLabelVar],
          restoreTensor(unary),
          parameters(transitionRef)
        )
    }

  private def tensorPayload(tensor: Tensor): TensorPayload =
    TensorPayload(tensor.shape, Backend.toDoubleSeq(tensor))

  private def restoreTensor(payload: TensorPayload): Tensor =
    Backend.tensorDouble(payload.values, payload.shape)

  private def outputModePayload(mode: NeuralOutputMode): OutputModePayload =
    mode match {
      case NeuralOutputMode.TensorOutput(outputShape) =>
        TensorOutputPayload(outputShape)
      case NeuralOutputMode.DiscreteOutput(domainSize) =>
        DiscreteOutputPayload(domainSize)
    }

  private def restoreOutputMode(payload: OutputModePayload): NeuralOutputMode =
    payload match {
      case TensorOutputPayload(outputShape) => NeuralOutputMode.TensorOutput(outputShape)
      case DiscreteOutputPayload(domainSize) => NeuralOutputMode.DiscreteOutput(domainSize)
    }

  private def domainPayload(domain: Domain[?]): DomainPayload =
    domain match {
      case BooleanDomain() =>
        BooleanDomainPayload
      case StringDomain(items) =>
        StringDomainPayload(items)
      case CategoricalDomain(items) =>
        CategoricalDomainPayload(items.map(_.asInstanceOf[Serializable]))
      case IndexDomain(size) =>
        IndexDomainPayload(size)
      case TensorDomain(shape) =>
        TensorDomainPayload(shape)
      case ParameterTensorDomain(shape, learnable) =>
        ParameterTensorDomainPayload(shape, learnable)
      case other =>
        throw new IllegalArgumentException(
          s"Unsupported domain type for serialization: ${other.getClass.getName}"
        )
    }

  private def restoreIndexedDomain(payload: DomainPayload): IndexedDomain[?] =
    payload match {
      case BooleanDomainPayload => BooleanDomain()
      case StringDomainPayload(items) => StringDomain(items)
      case CategoricalDomainPayload(items) => CategoricalDomain(items)
      case IndexDomainPayload(size) => IndexDomain(size)
      case other =>
        throw new IllegalArgumentException(s"Expected indexed domain payload, got $other")
    }

  private def restoreTensorDomain(payload: DomainPayload): TensorDomain =
    payload match {
      case TensorDomainPayload(shape) => TensorDomain(shape)
      case other =>
        throw new IllegalArgumentException(s"Expected tensor domain payload, got $other")
    }

  private def restoreParameterTensorDomain(payload: DomainPayload): ParameterTensorDomain =
    payload match {
      case ParameterTensorDomainPayload(shape, learnable) => ParameterTensorDomain(shape, learnable)
      case other =>
        throw new IllegalArgumentException(s"Expected parameter tensor domain payload, got $other")
    }
}

@SerialVersionUID(1L)
private final case class SerializedModel(
                                          version: Int,
                                          parameters: Seq[TensorPayload],
                                          variables: Seq[VariablePayload],
                                          factors: Seq[FactorPayload]
                                        ) extends Serializable

@SerialVersionUID(1L)
private final case class TensorPayload(shape: Seq[Int], values: Seq[Double]) extends Serializable

private sealed trait DomainPayload extends Serializable
@SerialVersionUID(1L) private case object BooleanDomainPayload extends DomainPayload
@SerialVersionUID(1L) private final case class StringDomainPayload(items: IndexedSeq[String]) extends DomainPayload
@SerialVersionUID(1L) private final case class CategoricalDomainPayload(items: IndexedSeq[Serializable]) extends DomainPayload
@SerialVersionUID(1L) private final case class IndexDomainPayload(size: Int) extends DomainPayload
@SerialVersionUID(1L) private final case class TensorDomainPayload(shape: Seq[Int]) extends DomainPayload
@SerialVersionUID(1L) private final case class ParameterTensorDomainPayload(shape: Seq[Int], learnable: Boolean) extends DomainPayload

private sealed trait VariablePayload extends Serializable
@SerialVersionUID(1L) private final case class DiscreteIndexVarPayload(id: Long, domain: DomainPayload) extends VariablePayload
@SerialVersionUID(1L) private final case class SequenceLabelVarPayload(id: Long, batchSize: Int, length: Int, numLabels: Int) extends VariablePayload
@SerialVersionUID(1L) private final case class LearnableTensorVarPayload(id: Long, parameterRef: Int, domain: DomainPayload) extends VariablePayload
@SerialVersionUID(1L) private final case class LookupVarPayload(id: Long, lookupIndex: Int, parameterRef: Int, domain: DomainPayload) extends VariablePayload
@SerialVersionUID(1L) private final case class ObservedTensorVarPayload(id: Long, value: TensorPayload, domain: DomainPayload) extends VariablePayload

private sealed trait OutputModePayload extends Serializable
@SerialVersionUID(1L) private final case class TensorOutputPayload(outputShape: Seq[Int]) extends OutputModePayload
@SerialVersionUID(1L) private final case class DiscreteOutputPayload(domainSize: Int) extends OutputModePayload

private sealed trait FactorPayload extends Serializable
@SerialVersionUID(1L) private final case class DenseTableFactorPayload(variableIds: Seq[Long], parameterRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class LabelEmbeddingFactorPayload(labelId: Long, embeddingId: Long, parameterRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class HierarchicalTensorFactorPayload(
                                                                                y1: Long,
                                                                                y2: Long,
                                                                                y3: Long,
                                                                                e1: Long,
                                                                                e2: Long,
                                                                                e3: Long,
                                                                                leftProjection: Int,
                                                                                rightProjection: Int,
                                                                                thirdProjection: Int
                                                                              ) extends FactorPayload
@SerialVersionUID(1L) private final case class PairwiseBPFactorPayload(v1: Long, v2: Long, table: TensorPayload) extends FactorPayload
@SerialVersionUID(1L) private final case class UnaryBPFactorPayload(variableId: Long, scores: TensorPayload) extends FactorPayload
@SerialVersionUID(1L) private final case class UnaryEmbeddingBPFactorPayload(variableId: Long, embeddingId: Long, parameterRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class EmbeddingPairwiseBPFactorPayload(v1: Long, v2: Long, embeddingId: Long, parameterRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class GeneralPairwiseBPFactorPayload(v1: Long, v2: Long, parameterRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class TriplewiseBPFactorPayload(v1: Long, v2: Long, v3: Long, parameterRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class NeuralFactorPayload(
                                                                      inputIds: Seq[Long],
                                                                      outputId: Long,
                                                                      parameterRef: Int,
                                                                      outputMode: OutputModePayload
                                                                    ) extends FactorPayload
@SerialVersionUID(1L) private final case class LinearChainCRFFactorPayload(variableId: Long, unaryPotentials: TensorPayload, transitionRef: Int) extends FactorPayload
@SerialVersionUID(1L) private final case class GloveFactorPayload(
                                                                 wordId: Long,
                                                                 contextId: Long,
                                                                 wordBiasId: Long,
                                                                 contextBiasId: Long,
                                                                 outputId: Long,
                                                                 lossWeight: Double
                                                               ) extends FactorPayload
