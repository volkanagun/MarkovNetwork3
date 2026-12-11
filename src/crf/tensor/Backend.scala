package crf.tensor

import torch.{DType, Device}
import torch.{Tensor as TorchTensor}

final case class StorchGpuTensor(storch: TorchTensor[? <: DType]) extends GpuTensor {
  override def shape: Seq[Int] =
    storch.sizes().map(_.asInstanceOf[Long].toInt)
}

final class StorchParameterTensor(initialValue: Tensor) extends ParameterTensor {
  private val raw: TorchTensor[? <: DType] = {
    val detached = Backend.unwrap(initialValue).detach()
    detached.requiresGrad_(true)
    detached
  }

  override def value: Tensor =
    Backend.wrap(raw)

  override def grad: Option[Tensor] =
    raw.grad().map(Backend.wrap)

  override def zeroGrad(): Unit =
    raw.grad().foreach(_.zero_())

  override def update(stepSize: Double): Unit =
    raw.grad().foreach { g =>
      raw.data().copy_(raw.data().sub(g.mul(stepSize)), false)
    }

  def assign(newValue: Tensor): Unit =
    raw.data().copy_(Backend.unwrap(newValue), false)

  private[crf] def rawTensor: TorchTensor[? <: DType] = raw
}

object Parameters {
  def fromTensor(tensor: Tensor): ParameterTensor =
    new StorchParameterTensor(tensor)

  def randn(shape: Seq[Int], scale: Double = 0.1): ParameterTensor =
    fromTensor(Backend.mulScalar(Backend.randn(shape), scale))
}

object Backend extends TensorOps {
  private val cudaAvailable = torch.cuda.isAvailable
  private val device: Device =
    sys.env.getOrElse("CRF_TENSOR_DEVICE", sys.props.getOrElse("crf.tensor.device", "auto"))
      .trim.toLowerCase(java.util.Locale.ROOT) match {
      case "cpu" => Device.CPU
      case "auto" => if (cudaAvailable) Device.CUDA else Device.CPU
      case "cuda" =>
        require(cudaAvailable, "CRF_TENSOR_DEVICE=cuda requires a CUDA-capable PyTorch runtime and NVIDIA driver")
        Device.CUDA
      case value => throw new IllegalArgumentException(s"Unknown CRF_TENSOR_DEVICE '$value'. Use auto, cpu, or cuda.")
    }
  private val torchPackageModule = Class.forName("torch.package$").getField("MODULE$").get(null)
  private val einsumMethod =
    torchPackageModule.getClass.getMethod("einsum", classOf[String], classOf[scala.collection.immutable.Seq[?]])

  private[crf] def wrap(tensor: TorchTensor[? <: DType]): StorchGpuTensor =
    StorchGpuTensor(tensor.to(device))

  private[crf] def unwrap(tensor: Tensor): TorchTensor[? <: DType] =
    tensor match {
      case StorchGpuTensor(storch) => storch
      case other =>
        throw new IllegalArgumentException(
          s"Backend only supports StorchGpuTensor, got ${other.getClass.getName}"
        )
    }

  override def zeros(shape: Seq[Int]): Tensor =
    wrap(torch.zeros(shape).to(device))

  override def ones(shape: Seq[Int]): Tensor =
    wrap(torch.ones(shape).to(device))

  override def randn(shape: Seq[Int]): Tensor =
    wrap(torch.randn(shape).to(device))

  override def scalar(value: Double): Tensor =
    wrap(torch.tensor(value).to(device).float())

  override def tensorDouble(values: Seq[Double], shape: Seq[Int]): Tensor =
    wrap(torch.tensor(values).to(device).float().reshape(shape*))

  override def tensorLong(values: Seq[Int], shape: Seq[Int]): Tensor =
    wrap(torch.tensor(values).to(device).long().reshape(shape*))

  /** Copy contiguous table rows directly on the tensor device, without Java heap materialization. */
  def copyRows(target: Tensor, targetStart: Int, source: Tensor, sourceStart: Int, count: Int): Unit = {
    if (count > 0)
      unwrap(target).slice(0, targetStart, targetStart + count, 1)
        .copy_(unwrap(source).slice(0, sourceStart, sourceStart + count, 1), false)
  }

  override def add(a: Tensor, b: Tensor): Tensor =
    wrap(unwrap(a).add(unwrap(b)))

  /** Accumulate a detached value without retaining an autograd graph or replacing target storage. */
  private[crf] def accumulateDetached(target: Tensor, value: Tensor): Unit = {
    unwrap(target).native.add_(unwrap(value).native.detach())
  }

  override def sub(a: Tensor, b: Tensor): Tensor =
    wrap(unwrap(a).sub(unwrap(b)))

  override def mul(a: Tensor, b: Tensor): Tensor =
    wrap(unwrap(a).mul(unwrap(b)))

  override def div(a: Tensor, b: Tensor): Tensor =
    wrap(unwrap(a).div(unwrap(b)))

  override def addScalar(x: Tensor, v: Double): Tensor =
    wrap(unwrap(x).add(v))

  override def mulScalar(x: Tensor, v: Double): Tensor =
    wrap(unwrap(x).mul(v))

  override def matmul(a: Tensor, b: Tensor): Tensor =
    wrap(torch.matmul(unwrap(a), unwrap(b)))

  override def neg(x: Tensor): Tensor =
    mulScalar(x, -1.0)

  override def log(x: Tensor): Tensor =
    wrap(unwrap(x).log())

  override def exp(x: Tensor): Tensor =
    wrap(unwrap(x).exp())

  override def abs(x: Tensor): Tensor =
    wrap(unwrap(x).abs())

  override def clampMin(x: Tensor, minValue: Double): Tensor =
    wrap(unwrap(x).clamp(minValue))

  override def sum(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).sum(Seq(axis)))

  override def sumAll(x: Tensor): Tensor =
    wrap(unwrap(x).sum())

  override def meanAll(x: Tensor): Tensor =
    wrap(unwrap(x).mean())

  override def max(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).max(axis, false).values)

  override def maxAll(x: Tensor): Tensor =
    wrap(unwrap(x).max())

  override def argmax(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).argmax(axis, false))

  override def logSumExp(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).logsumexp(axis))

  override def softmax(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).softmax(axis))

  override def unsqueeze(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).unsqueeze(axis))

  override def squeeze(x: Tensor, axis: Int): Tensor =
    wrap(unwrap(x).squeeze(axis))

  override def reshape(x: Tensor, shape: Seq[Int]): Tensor =
    wrap(unwrap(x).reshape(shape*))

  override def permute(x: Tensor, axes: Seq[Int]): Tensor =
    wrap(unwrap(x).permute(axes*))

  override def slice(x: Tensor, axis: Int, start: Int, end: Int): Tensor =
    wrap(unwrap(x).slice(axis, start, end, 1))

  override def gatherLastDim(tensor: Tensor, index: Tensor): Tensor = {
    val values = unwrap(tensor)
    val axis = values.dim - 1
    val idx = unwrap(index).long().unsqueeze(axis)
    wrap(values.gather(axis, idx).squeeze(axis))
  }

  override def indexSelect(x: Tensor, axis: Int, index: Tensor): Tensor =
    wrap(unwrap(x).index_select(axis, unwrap(index).long()))

  override def gather2D(matrix: Tensor, rowIndex: Tensor, colIndex: Tensor): Tensor = {
    val rows = unwrap(rowIndex).long()
    val cols = unwrap(colIndex).long()
    val outputShape = rowIndex.shape

    val flatRows = rows.flatten()
    val flatCols = cols.flatten().unsqueeze(1)
    val selectedRows = torch.index_select(unwrap(matrix), 0, flatRows)
    val gathered = selectedRows.gather(1, flatCols).squeeze(1)

    wrap(gathered.view(outputShape*))
  }

  override def gatherBatchLastDim(tensor: Tensor, index: Tensor): Tensor = {
    val idx = unwrap(index).long().unsqueeze(1)
    wrap(unwrap(tensor).gather(1, idx).squeeze(1))
  }

  override def arange(n: Int): Tensor =
    wrap(torch.arange(n).to(device).long())

  override def toLong(x: Tensor): Tensor =
    wrap(unwrap(x).long())

  override def stack(xs: Seq[Tensor], axis: Int): Tensor =
    wrap(torch.stack(xs.map(unwrap), axis))

  override def concat(xs: Seq[Tensor], axis: Int): Tensor =
    wrap(torch.cat(xs.map(unwrap), axis))

  override def einsum(equation: String, tensors: Seq[Tensor]): Tensor =
    wrap(
      einsumMethod
        .invoke(torchPackageModule, equation, tensors.map(unwrap))
        .asInstanceOf[TorchTensor[? <: DType]]
    )

  override def detach(x: Tensor): Tensor =
    wrap(unwrap(x).detach())

  override def backward(x: Tensor): Unit =
    unwrap(x).backward()

  override def itemDouble(x: Tensor): Double =
    unwrap(x).item() match {
      case n: java.lang.Number => n.doubleValue()
      case other               => other.toString.toDouble
    }

  override def itemLong(x: Tensor): Long =
    unwrap(x).item() match {
      case n: java.lang.Number => n.longValue()
      case other               => other.toString.toLong
    }

  override def toDoubleSeq(x: Tensor): Seq[Double] =
    unwrap(x).detach().cpu().double().flatten().toSeq

  override def oneHot(index: Int, size: Int): Tensor =
    tensorDouble((0 until size).map(i => if i == index then 1.0 else 0.0), Seq(size))

  override def deviceName: String =
    if device == Device.CUDA then "cuda" else "cpu"
}
