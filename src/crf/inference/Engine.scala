package crf.inference

import crf.model._
import crf.variable._
import crf.tensor._
import scala.collection.mutable

trait InferenceResult {
  def marginals: Map[Variable, Tensor]
  def decoding: Map[Variable, Any]
}

trait InferenceEngine {
  def initialize(model: FactorGraphModel): Unit
  def run(model: FactorGraphModel): InferenceResult
  def marginals(model: FactorGraphModel): Map[Variable, Tensor]
}
