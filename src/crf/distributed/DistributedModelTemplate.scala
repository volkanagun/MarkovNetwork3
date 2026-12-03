package crf.distributed

import crf.inference.{InferenceEngine, LoopyBP, MeanField}
import crf.io.BinaryModelSerializer
import crf.model.{FactorGraphModel, ModelTemplate}
import crf.tensor.{Backend, Tensor}
import crf.train.SupervisedNeuralExample
import crf.variable.{DiscreteVar, Variable}

import java.io.Serializable

final case class SerializedModelWorkItem[P <: Serializable](
                                                             instanceId: Long,
                                                             modelBytes: Array[Byte],
                                                             payload: P
                                                           ) extends Serializable

trait DistributedModelOperation[-P <: Serializable, +R <: Serializable] extends Serializable {
  def apply(model: FactorGraphModel, payload: P): R
}

final case class SerializedInferenceResult(
                                            marginals: Map[Long, TensorSnapshot],
                                            decoding: Map[Long, Long]
                                          ) extends Serializable

sealed trait DistributedInferenceOperationSettings extends Serializable {
  def createEngine(): InferenceEngine
}

object DistributedInferenceOperationSettings {
  final case class MeanFieldSettings(
                                      maxIterations: Int = 10,
                                      damping: Double = 0.0,
                                      tolerance: Double = 1e-4
                                    ) extends DistributedInferenceOperationSettings {
    override def createEngine(): InferenceEngine =
      new MeanField(maxIterations = maxIterations, damping = damping, tolerance = tolerance)
  }

  final case class LoopyBPSettings(
                                    maxIterations: Int = 10
                                  ) extends DistributedInferenceOperationSettings {
    override def createEngine(): InferenceEngine =
      new LoopyBP(maxIterations = maxIterations)
  }
}

object DistributedModelOperation {
  def inference(
                 settings: DistributedInferenceOperationSettings = DistributedInferenceOperationSettings.MeanFieldSettings()
               ): DistributedModelOperation[UnitPayload, SerializedInferenceResult] =
    new DistributedModelOperation[UnitPayload, SerializedInferenceResult] {
      override def apply(model: FactorGraphModel, payload: UnitPayload): SerializedInferenceResult = {
        val result = settings.createEngine().run(model)
        val marginals = result.marginals.map { case (variable, belief) =>
          variable.id -> TensorSnapshot.fromTensor(belief)
        }
        val decoding = result.decoding.collect {
          case (variable, value: Tensor) =>
            variable.id -> Backend.itemLong(value)
          case (variable, value: Long) =>
            variable.id -> value
          case (variable, value: Int) =>
            variable.id -> value.toLong
        }
        SerializedInferenceResult(marginals, decoding)
      }
    }
}

final case class UnitPayload() extends Serializable

private final case class ApplyModelOperation[P <: Serializable, R <: Serializable](
                                                                                     operation: DistributedModelOperation[P, R]
                                                                                   ) extends DistributedFunction[SerializedModelWorkItem[P], R] {
  override def apply(value: SerializedModelWorkItem[P]): R =
    operation(BinaryModelSerializer.loadFromBytes(value.modelBytes), value.payload)
}

final class DistributedModelTemplate[E, O](
                                            underlying: ModelTemplate[E, O],
                                            runtimeSettings: DistributedExecutionSettings = DistributedExecutionSettings()
                                          ) {

  def prepareWorkload[P <: Serializable](
                                          examples: Seq[E],
                                          operation: DistributedOperationKind = DistributedOperationKind.Custom,
                                          expectedRuns: Int = 1
                                        )(
                                          payloadFn: (E, O, FactorGraphModel) => P
                                        ): PreparedWorkload[SerializedModelWorkItem[P]] = {
    if (runtimeSettings.forceIgnite) {
      IgniteDistributedRuntime.prepareIgniteStreaming(
        examples.iterator.zipWithIndex.map { case (example, index) =>
          val instance = underlying.instantiateWithId(example, index.toLong)
          SerializedModelWorkItem[P](
            instanceId = instance.instanceId,
            modelBytes = BinaryModelSerializer.saveToBytes(instance.model),
            payload = payloadFn(example, instance.outputs, instance.model)
          )
        },
        settings = runtimeSettings,
        expectedRuns = expectedRuns,
        decisionReason = "forceIgnite enabled; streamed directly to Ignite shared memory"
      )
    } else {
      val items = examples.zipWithIndex.map { case (example, index) =>
        val instance = underlying.instantiateWithId(example, index.toLong)
        SerializedModelWorkItem[P](
          instanceId = instance.instanceId,
          modelBytes = BinaryModelSerializer.saveToBytes(instance.model),
          payload = payloadFn(example, instance.outputs, instance.model)
        )
      }

      IgniteDistributedRuntime.prepare(
        items,
        operation = operation,
        settings = runtimeSettings,
        expectedRuns = expectedRuns
      )
    }
  }

  def run[P <: Serializable, R <: Serializable](
                                                 examples: Seq[E],
                                                 operation: DistributedModelOperation[P, R],
                                                 operationKind: DistributedOperationKind = DistributedOperationKind.Custom,
                                                 expectedRuns: Int = 1
                                               )(
                                                 payloadFn: (E, O, FactorGraphModel) => P
                                               ): DistributedRunReport[R] = {
    val workload = prepareWorkload(
      examples,
      operation = operationKind,
      expectedRuns = expectedRuns
    )(payloadFn)

    try {
      IgniteDistributedRuntime.run(
        workload,
        ApplyModelOperation(operation)
      )
    } finally workload.close()
  }

  def prepareSupervisedInferenceWorkload(
                                          examples: Seq[E],
                                          expectedRuns: Int = 1
                                        )(
                                          discreteTargetFn: (E, O) => Map[DiscreteVar, Int]
                                        ): PreparedWorkload[SerializedLBFGSExample] = {
    if (runtimeSettings.forceIgnite) {
      IgniteDistributedRuntime.prepareIgniteStreaming(
        examples.iterator.zipWithIndex.map { case (example, index) =>
          val trainingExample =
            underlying.supervisedInferenceExampleWithId(example, index.toLong) { (currentExample, outputs) =>
              discreteTargetFn(currentExample, outputs)
            }
          SerializedLBFGSExample.from(trainingExample)
        },
        settings = runtimeSettings,
        expectedRuns = expectedRuns,
        decisionReason = "forceIgnite enabled; streamed training examples directly to Ignite shared memory"
      )
    } else {
      val serialized = examples.zipWithIndex.map { case (example, index) =>
        val trainingExample =
          underlying.supervisedInferenceExampleWithId(example, index.toLong) { (currentExample, outputs) =>
            discreteTargetFn(currentExample, outputs)
          }
        SerializedLBFGSExample.from(trainingExample)
      }

      IgniteDistributedRuntime.prepare(
        serialized,
        operation = DistributedOperationKind.LossAndGradient,
        settings = runtimeSettings,
        expectedRuns = expectedRuns
      )
    }
  }

  def prepareSupervisedNeuralWorkload(
                                       examples: Seq[E],
                                       expectedRuns: Int = 1
                                     )(
                                       targetFn: (E, O) => SupervisedNeuralExample
                                     ): PreparedWorkload[SerializedLBFGSExample] = {
    if (runtimeSettings.forceIgnite) {
      IgniteDistributedRuntime.prepareIgniteStreaming(
        examples.iterator.zipWithIndex.map { case (example, index) =>
          val trainingExample =
            underlying.supervisedNeuralExampleWithId(example, index.toLong)(targetFn)
          SerializedLBFGSExample.from(trainingExample)
        },
        settings = runtimeSettings,
        expectedRuns = expectedRuns,
        decisionReason = "forceIgnite enabled; streamed neural examples directly to Ignite shared memory"
      )
    } else {
      val serialized = examples.zipWithIndex.map { case (example, index) =>
        val trainingExample =
          underlying.supervisedNeuralExampleWithId(example, index.toLong)(targetFn)
        SerializedLBFGSExample.from(trainingExample)
      }

      IgniteDistributedRuntime.prepare(
        serialized,
        operation = DistributedOperationKind.LossAndGradient,
        settings = runtimeSettings,
        expectedRuns = expectedRuns
      )
    }
  }
}
