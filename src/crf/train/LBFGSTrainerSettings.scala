package crf.train

import crf.inference.{InferenceEngine, MeanField}

object DefaultLBFGSInference {
  def createEngine(): InferenceEngine = new MeanField()
}

trait LBFGSSettings {
  def maxIterations: Int
  def memorySize: Int
  def initialStepSize: Double
  def tolerance: Double
  def batchSize: Int
  def batchSeed: Long
  def logger: TrainingLogger
}

final case class LBFGSTrainerSettings(
  inferenceFactory: () => InferenceEngine = DefaultLBFGSInference.createEngine,
  maxIterations: Int = 50,
  memorySize: Int = 10,
  initialStepSize: Double = 1.0,
  tolerance: Double = 1e-6,
  batchSize: Int = Int.MaxValue,
  batchSeed: Long = 0L,
  logger: TrainingLogger = TrainingLogger.Console
) extends LBFGSSettings
