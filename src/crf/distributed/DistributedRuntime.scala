package crf.distributed

import org.apache.ignite.{Ignite, IgniteServer, InitParameters}
import org.apache.ignite.client.{BasicAuthenticator, IgniteClient}
import org.apache.ignite.compute.{ComputeJob, JobDescriptor, JobExecutionContext, JobExecutionOptions, JobTarget}
import org.apache.ignite.deployment.DeploymentUnit
import org.apache.ignite.marshalling.{Marshaller, UnsupportedObjectTypeMarshallingException}
import org.apache.ignite.network.ClusterNode
import org.apache.ignite.table.{QualifiedName, Tuple}

import java.io.*
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.util.Base64
import java.util.Comparator
import java.util.concurrent.{Callable, CompletableFuture, Executors, TimeUnit, TimeoutException}
import scala.collection.mutable
import scala.jdk.CollectionConverters.*

enum DistributedExecutionMode {
  case Local
  case Ignite
}

enum IgniteConnectionMode {
  case Client
  case EmbeddedNode
}

enum IgniteComputePlacement {
  case Auto
  case Colocated
  case LocalNode
}

enum DistributedOperationKind {
  case LossAndGradient
  case Inference
  case Custom
}

final case class WorkloadSummary(
                                  itemCount: Int,
                                  totalItemBytes: Long,
                                  averageItemBytes: Long,
                                  broadcastBytesPerRun: Long = 0L,
                                  expectedRuns: Int = 1,
                                  availableParallelism: Int = math.max(1, Runtime.getRuntime.availableProcessors())
                                ) extends Serializable

final case class DistributionDecision(
                                       mode: DistributedExecutionMode,
                                       reason: String
                                     ) extends Serializable

trait DistributionModel extends Serializable {
  def decide(
              operation: DistributedOperationKind,
              summary: WorkloadSummary,
              settings: DistributedExecutionSettings
            ): DistributionDecision
}

final case class OverheadAwareDistributionModel(
                                                 minItemsForIgnite: Int = 64,
                                                 minTotalBytesForIgnite: Long = 64L * 1024L * 1024L,
                                                 minAverageItemBytesForIgnite: Long = 256L * 1024L,
                                                 minExpectedRunsForIgnite: Int = 3,
                                                 localHeapBudgetBytes: Long = 512L * 1024L * 1024L,
                                                 allowedOperations: Set[DistributedOperationKind] =
                                                   Set(
                                                     DistributedOperationKind.LossAndGradient,
                                                     DistributedOperationKind.Inference,
                                                     DistributedOperationKind.Custom
                                                   )
                                               ) extends DistributionModel {

  override def decide(
                       operation: DistributedOperationKind,
                       summary: WorkloadSummary,
                       settings: DistributedExecutionSettings
                     ): DistributionDecision = {
    val remoteAvailable = settings.cluster.hasRemoteExecutionEndpoint

    if (!allowedOperations.contains(operation)) {
      if (settings.allowLocalFallback) {
        DistributionDecision(
          DistributedExecutionMode.Local,
          s"$operation is disabled in the distribution model"
        )
      } else {
        throw new IllegalArgumentException(s"$operation is disabled in the distribution model")
      }
    } else if (settings.forceIgnite) {
      if (!remoteAvailable) {
        throw new IllegalArgumentException(
          s"forceIgnite is enabled but ${settings.cluster.missingConfigurationReason}"
        )
      }
      DistributionDecision(
        DistributedExecutionMode.Ignite,
        s"forceIgnite enabled using ${settings.cluster.executionEndpointDescription}"
      )
    } else if (!remoteAvailable) {
      DistributionDecision(DistributedExecutionMode.Local, settings.cluster.missingConfigurationReason)
    } else if (
      settings.preferSharedMemory &&
        summary.totalItemBytes >= localHeapBudgetBytes
    ) {
      DistributionDecision(
        DistributedExecutionMode.Ignite,
        s"serialized workload ${summary.totalItemBytes}B exceeds local heap budget $localHeapBudgetBytes B"
      )
    } else if (
      summary.expectedRuns >= minExpectedRunsForIgnite &&
        summary.itemCount >= minItemsForIgnite &&
        (
          summary.totalItemBytes >= minTotalBytesForIgnite ||
            summary.averageItemBytes >= minAverageItemBytesForIgnite
          )
    ) {
      DistributionDecision(
        DistributedExecutionMode.Ignite,
        s"workload large enough to amortize Ignite overhead: items=${summary.itemCount} bytes=${summary.totalItemBytes}"
      )
    } else {
      DistributionDecision(DistributedExecutionMode.Local, "local execution is cheaper for this workload")
    }
  }
}

final case class IgniteAuthenticationSettings(
                                               username: String,
                                               password: String
                                             ) extends Serializable

final case class IgniteDeploymentSettings(
                                           useDeploymentUnit: Boolean = false,
                                           unitId: String = "markovnetwork3-distributed",
                                           version: String = "1.0.0",
                                           autoDeploy: Boolean = false,
                                           archivePath: Option[String] = None,
                                           restBaseUrl: Option[String] = None,
                                           deployMode: String = "MAJORITY"
                                         ) extends Serializable {
  def shouldUseDeploymentUnit(connectionMode: IgniteConnectionMode): Boolean =
    connectionMode == IgniteConnectionMode.Client || useDeploymentUnit || autoDeploy
}

final case class IgniteWorkloadTableSettings(
                                              schemaName: String = "PUBLIC",
                                              tableName: String = "CRF_DISTRIBUTED_WORKLOAD",
                                              autoCreate: Boolean = true,
                                              deleteRowsOnClose: Boolean = true,
                                              uploadBatchSize: Int = 256
                                            ) extends Serializable

final case class IgniteClusterInitializationSettings(
                                                      clusterName: String,
                                                      metaStorageNodeNames: Seq[String],
                                                      cmgNodeNames: Seq[String] = Seq.empty,
                                                      clusterConfiguration: Option[String] = None,
                                                      autoInitializeIfNeeded: Boolean = false,
                                                      waitBeforeInitMillis: Long = 3000L
                                                    ) extends Serializable

final case class IgniteEmbeddedNodeSettings(
                                             nodeFinderAddresses: Seq[String] = Seq.empty,
                                             nodeName: String = s"crf-distributed-node-${ProcessHandle.current().pid()}",
                                             workDir: String = "target/ignite-embedded",
                                             cleanWorkDirOnStart: Boolean = false,
                                             configPath: Option[String] = None,
                                             networkPort: Int = 3345,
                                             restPort: Int = 10301,
                                             clientConnectorPort: Int = 10801,
                                             computeThreadPoolSize: Option[Int] = None,
                                             waitForClusterInitTimeoutMillis: Long = 60000L,
                                             clusterInitialization: Option[IgniteClusterInitializationSettings] = None
                                           ) extends Serializable {
  def isConfigured: Boolean =
    configPath.nonEmpty || nodeFinderAddresses.nonEmpty
}

final case class IgniteClusterSettings(
                                        connectionMode: IgniteConnectionMode = IgniteConnectionMode.Client,
                                        clientAddresses: Seq[String] = Seq.empty,
                                        clientName: String = "crf-distributed-client",
                                        connectTimeoutMillis: Long = 5000L,
                                        operationTimeoutMillis: Long = 0L,
                                        backgroundReconnectIntervalMillis: Long = 30000L,
                                        heartbeatIntervalMillis: Long = 30000L,
                                        heartbeatTimeoutMillis: Long = 5000L,
                                        metricsEnabled: Boolean = false,
                                        embeddedNode: IgniteEmbeddedNodeSettings = IgniteEmbeddedNodeSettings(),
                                        computePlacement: IgniteComputePlacement = IgniteComputePlacement.Auto,
                                        authentication: Option[IgniteAuthenticationSettings] = None,
                                        deployment: IgniteDeploymentSettings = IgniteDeploymentSettings(),
                                        workloadTable: IgniteWorkloadTableSettings = IgniteWorkloadTableSettings()
                                      ) extends Serializable {

  def hasRemoteExecutionEndpoint: Boolean =
    connectionMode match {
      case IgniteConnectionMode.Client       => clientAddresses.nonEmpty
      case IgniteConnectionMode.EmbeddedNode => embeddedNode.isConfigured
    }

  def missingConfigurationReason: String =
    connectionMode match {
      case IgniteConnectionMode.Client =>
        "no Ignite client addresses were configured"

      case IgniteConnectionMode.EmbeddedNode =>
        "no embedded Ignite node configuration was provided; set nodeFinderAddresses or configPath"
    }

  def executionEndpointDescription: String =
    connectionMode match {
      case IgniteConnectionMode.Client =>
        s"Ignite 3 thin client (${clientAddresses.mkString(", ")})"

      case IgniteConnectionMode.EmbeddedNode =>
        embeddedNode.configPath match {
          case Some(path) => s"embedded Ignite node config at ${Path.of(path).toAbsolutePath}"
          case None       => s"embedded Ignite node joining ${embeddedNode.nodeFinderAddresses.mkString(", ")}"
        }
    }

  def resolvedComputePlacement: IgniteComputePlacement =
    computePlacement match {
      case IgniteComputePlacement.Auto =>
        if (
          connectionMode == IgniteConnectionMode.EmbeddedNode &&
          !deployment.shouldUseDeploymentUnit(connectionMode)
        ) IgniteComputePlacement.LocalNode
        else IgniteComputePlacement.Colocated

      case explicit => explicit
    }
}

object IgniteClusterSettings {

  def client(
              addresses: Seq[String],
              clientName: String = "crf-distributed-client",
              deploymentUnitId: String = "markovnetwork3-distributed",
              deploymentVersion: String = "1.0.0",
              computePlacement: IgniteComputePlacement = IgniteComputePlacement.Colocated
            ): IgniteClusterSettings =
    IgniteClusterSettings(
      connectionMode = IgniteConnectionMode.Client,
      clientAddresses = addresses,
      clientName = clientName,
      computePlacement = computePlacement,
      deployment = IgniteDeploymentSettings(
        useDeploymentUnit = true,
        unitId = deploymentUnitId,
        version = deploymentVersion,
        autoDeploy = false
      )
    )
}

final case class DistributedExecutionSettings(
                                               distributionModel: DistributionModel = OverheadAwareDistributionModel(),
                                               cluster: IgniteClusterSettings = IgniteClusterSettings(),
                                               preferSharedMemory: Boolean = true,
                                               forceIgnite: Boolean = false,
                                               allowLocalFallback: Boolean = true,
                                               parallelism: Int = math.max(1, Runtime.getRuntime.availableProcessors())
                                             ) extends Serializable

trait DistributedFunction[-A <: Serializable, +R <: Serializable] extends Serializable {
  def apply(value: A): R
}

trait DistributedContextFunction[-A <: Serializable, +R <: Serializable] extends DistributedFunction[A, R] {
  def apply(context: JobExecutionContext, value: A): R

  override final def apply(value: A): R =
    throw new UnsupportedOperationException("This distributed function requires an Ignite job context")
}

final case class DistributedRunReport[+R <: Serializable](
                                                            results: Vector[R],
                                                            mode: DistributedExecutionMode,
                                                            summary: WorkloadSummary,
                                                            decisionReason: String
                                                          ) extends Serializable

final class PreparedWorkload[V <: Serializable] private[distributed] (
                                                                       val executionMode: DistributedExecutionMode,
                                                                       val summary: WorkloadSummary,
                                                                       val decisionReason: String,
                                                                       val settings: DistributedExecutionSettings,
                                                                       val localItems: Vector[V],
                                                                       val resourceName: Option[String],
                                                                       val workloadId: Option[String],
                                                                       val keys: Vector[Long],
                                                                       private val ownsRows: Boolean = true
                                                                     ) extends AutoCloseable with Serializable {

  private[crf] def selectItems(indices: Vector[Int]): PreparedWorkload[V] =
    new PreparedWorkload[V](
      executionMode, summary.copy(itemCount = indices.size), decisionReason, settings,
      if (executionMode == DistributedExecutionMode.Local) indices.map(localItems) else Vector.empty,
      resourceName, workloadId,
      if (executionMode == DistributedExecutionMode.Ignite) indices.map(keys) else Vector.empty,
      ownsRows = false
    )

  override def close(): Unit =
    if (
      ownsRows && executionMode == DistributedExecutionMode.Ignite &&
        settings.cluster.workloadTable.deleteRowsOnClose
    ) {
      for {
        tableName <- resourceName
        currentWorkloadId <- workloadId
      } {
        val runtime = IgniteSharedRuntime.getOrStart(settings.cluster)
        IgniteWorkloadStore.deleteWorkload(
          runtime.ignite,
          tableName,
          currentWorkloadId,
          keys,
          settings.cluster.workloadTable.uploadBatchSize
        )
      }
    }
}

object IgniteDistributedRuntime {
  def summarize[V <: Serializable](
                                    items: Seq[V],
                                    expectedRuns: Int = 1,
                                    broadcastBytesPerRun: Long = 0L,
                                    parallelism: Int = math.max(1, Runtime.getRuntime.availableProcessors())
                                  ): WorkloadSummary = {
    val sizes = items.iterator.map(SerializationSupport.sizeOf).toVector
    val totalBytes = sizes.map(_.toLong).sum
    val average =
      if (sizes.isEmpty) 0L
      else totalBytes / sizes.size
    WorkloadSummary(
      itemCount = items.size,
      totalItemBytes = totalBytes,
      averageItemBytes = average,
      broadcastBytesPerRun = broadcastBytesPerRun,
      expectedRuns = expectedRuns,
      availableParallelism = parallelism
    )
  }

  def prepare[V <: Serializable](
                                  items: Seq[V],
                                  operation: DistributedOperationKind,
                                  settings: DistributedExecutionSettings,
                                  expectedRuns: Int = 1,
                                  broadcastBytesPerRun: Long = 0L
                                ): PreparedWorkload[V] = {
    val summary = summarize(
      items,
      expectedRuns = expectedRuns,
      broadcastBytesPerRun = broadcastBytesPerRun,
      parallelism = settings.parallelism
    )
    val decision = settings.distributionModel.decide(operation, summary, settings)

    decision.mode match {
      case DistributedExecutionMode.Local =>
        new PreparedWorkload[V](
          executionMode = DistributedExecutionMode.Local,
          summary = summary,
          decisionReason = decision.reason,
          settings = settings,
          localItems = items.toVector,
          resourceName = None,
          workloadId = None,
          keys = Vector.empty
        )

      case DistributedExecutionMode.Ignite =>
        uploadToIgnite(
          items.iterator,
          settings,
          decision.reason,
          expectedRuns,
          broadcastBytesPerRun
        )
    }
  }

  def prepareIgniteStreaming[V <: Serializable](
                                                 items: Iterator[V],
                                                 settings: DistributedExecutionSettings,
                                                 expectedRuns: Int = 1,
                                                 broadcastBytesPerRun: Long = 0L,
                                                 decisionReason: String = "streamed directly to Ignite shared memory"
                                               ): PreparedWorkload[V] =
    uploadToIgnite(
      items,
      settings,
      decisionReason,
      expectedRuns,
      broadcastBytesPerRun
    )

  def shutdown(settings: IgniteClusterSettings): Unit =
    IgniteSharedRuntime.shutdown(settings)

  def shutdownAll(): Unit =
    IgniteSharedRuntime.shutdownAll()

  def computeNodes(settings: IgniteClusterSettings): Vector[ClusterNode] =
    IgniteSharedRuntime.getOrStart(settings).ignite.clusterNodes().asScala.toVector.sortBy(_.name())

  def runInlineOnNodes[V <: Serializable, R <: Serializable](
                                                                                 settings: IgniteClusterSettings,
                                                                                 nodes: Vector[ClusterNode],
                                                                                 items: Vector[V],
                                                                                 function: DistributedContextFunction[V, R]
                                                                               ): Vector[R] = {
    val runtime = IgniteSharedRuntime.getOrStart(settings)
    IgniteDeploymentSupport.ensureDeployed(settings)
    val descriptor = IgniteComputeSupport.remoteFunctionJobDescriptor(settings, classOf[InlineFunctionJob])
    val functionBytes = SerializationSupport.encode(function, "distributed function")
    val requests = items.zipWithIndex.map { case (item, index) =>
      val request = InlineFunctionRequest(SerializationSupport.encode(item, "inline workload item"), functionBytes)
      runtime.ignite.compute().executeAsync(
        JobTarget.node(nodes(index % nodes.size)),
        descriptor,
        SerializationSupport.encode(request, "inline function request")
      )
    }
    CompletableFuture.allOf(requests*).join()
    requests.map(result => SerializationSupport.decode[R](result.join()))
  }

  def run[V <: Serializable, R <: Serializable](
                                                 workload: PreparedWorkload[V],
                                                 function: DistributedFunction[V, R]
                                               ): DistributedRunReport[R] =
    workload.executionMode match {
      case DistributedExecutionMode.Local =>
        DistributedRunReport(
          workload.localItems.map(function.apply),
          DistributedExecutionMode.Local,
          workload.summary,
          workload.decisionReason
        )

      case DistributedExecutionMode.Ignite =>
        val runtime = IgniteSharedRuntime.getOrStart(workload.settings.cluster)
        IgniteDeploymentSupport.ensureDeployed(workload.settings.cluster)

        val tableName = workload.resourceName.getOrElse(
          throw new IllegalStateException("Ignite workload is missing its table name")
        )
        val currentWorkloadId = workload.workloadId.getOrElse(
          throw new IllegalStateException("Ignite workload is missing its workload id")
        )
        val jobDescriptor = IgniteComputeSupport.remoteFunctionJobDescriptor(workload.settings.cluster)
        val serializedFunction = SerializationSupport.encode(function, "distributed function")
        val threadCount = math.max(1, math.min(workload.settings.parallelism, workload.keys.size))
        val executor = Executors.newFixedThreadPool(threadCount)

        try {
          val futures = workload.keys.zipWithIndex.map { case (key, index) =>
            executor.submit(
              new Callable[(Int, R)] {
                override def call(): (Int, R) = {
                  val request = RemoteFunctionRequest(
                    qualifiedTableName = tableName,
                    workloadId = currentWorkloadId,
                    itemKey = key,
                    functionBytes = serializedFunction
                  )
                  val resultBytes = runtime.ignite.compute().execute(
                    IgniteComputeSupport.remoteJobTarget(runtime, workload.settings.cluster, tableName, currentWorkloadId, key),
                    jobDescriptor,
                    SerializationSupport.encode(request, "remote function request")
                  )
                  index -> SerializationSupport.decode[R](resultBytes)
                }
              }
            )
          }

          val ordered = Array.ofDim[Any](workload.keys.size)
          futures.foreach { future =>
            val (index, result) = future.get()
            ordered(index) = result
          }

          DistributedRunReport(
            ordered.iterator.map(_.asInstanceOf[R]).toVector,
            DistributedExecutionMode.Ignite,
            workload.summary,
            workload.decisionReason
          )
        } finally {
          executor.shutdown()
          executor.awaitTermination(1L, TimeUnit.MINUTES)
        }
    }

  private def uploadToIgnite[V <: Serializable](
                                                  items: Iterator[V],
                                                  settings: DistributedExecutionSettings,
                                                  decisionReason: String,
                                                  expectedRuns: Int,
                                                  broadcastBytesPerRun: Long
                                                ): PreparedWorkload[V] = {
    if (!settings.cluster.hasRemoteExecutionEndpoint) {
      throw new IllegalArgumentException(settings.cluster.missingConfigurationReason)
    }

    val runtime = IgniteSharedRuntime.getOrStart(settings.cluster)
    val tableName = IgniteWorkloadStore.ensureTable(runtime.ignite, settings.cluster.workloadTable)
    val workloadId = java.util.UUID.randomUUID().toString
    val keys = mutable.ArrayBuffer.empty[Long]
    var totalBytes = 0L
    var count = 0

    IgniteWorkloadStore.putItems(
      runtime.ignite,
      tableName,
      workloadId,
      items.map { item =>
        val bytes = SerializationSupport.encode(item, "distributed workload item")
        totalBytes += bytes.length.toLong
        val key = count.toLong
        keys += key
        count += 1
        key -> bytes
      },
      settings.cluster.workloadTable.uploadBatchSize
    )

    val averageBytes =
      if (count == 0) 0L
      else totalBytes / count.toLong

    new PreparedWorkload[V](
      executionMode = DistributedExecutionMode.Ignite,
      summary = WorkloadSummary(
        itemCount = count,
        totalItemBytes = totalBytes,
        averageItemBytes = averageBytes,
        broadcastBytesPerRun = broadcastBytesPerRun,
        expectedRuns = expectedRuns,
        availableParallelism = settings.parallelism
      ),
      decisionReason = decisionReason,
      settings = settings,
      localItems = Vector.empty,
      resourceName = Some(tableName),
      workloadId = Some(workloadId),
      keys = keys.toVector
    )
  }
}

final case class RemoteFunctionRequest(
                                        qualifiedTableName: String,
                                        workloadId: String,
                                        itemKey: Long,
                                        functionBytes: Array[Byte]
                                      ) extends Serializable

private final case class InlineFunctionRequest(itemBytes: Array[Byte], functionBytes: Array[Byte]) extends Serializable

final class InlineFunctionJob extends ComputeJob[Array[Byte], Array[Byte]] {
  override def inputMarshaller(): Marshaller[Array[Byte], Array[Byte]] = ByteArrayWireMarshaller
  override def resultMarshaller(): Marshaller[Array[Byte], Array[Byte]] = ByteArrayWireMarshaller

  override def executeAsync(context: JobExecutionContext, arg: Array[Byte]): CompletableFuture[Array[Byte]] =
    CompletableFuture.completedFuture {
      val request = SerializationSupport.decode[InlineFunctionRequest](arg)
      val item = SerializationSupport.decode[Serializable](request.itemBytes)
      val function = SerializationSupport.decode[DistributedContextFunction[Serializable, Serializable]](request.functionBytes)
      RemoteFunctionJob.notifyExecution(context, item, function)
      SerializationSupport.encode(function(context, item), "inline function result")
    }
}

final class RemoteFunctionJob extends ComputeJob[Array[Byte], Array[Byte]] {
  override def inputMarshaller(): Marshaller[Array[Byte], Array[Byte]] =
    ByteArrayWireMarshaller

  override def resultMarshaller(): Marshaller[Array[Byte], Array[Byte]] =
    ByteArrayWireMarshaller

  override def executeAsync(context: JobExecutionContext, arg: Array[Byte]): CompletableFuture[Array[Byte]] =
    CompletableFuture.completedFuture {
      val request = SerializationSupport.decode[RemoteFunctionRequest](arg)
      val table = context.ignite().tables().table(QualifiedName.parse(request.qualifiedTableName))
      if (table == null) {
        throw new IllegalArgumentException(s"Distributed workload table ${request.qualifiedTableName} does not exist")
      }

      val value = table.keyValueView().get(null, IgniteWorkloadStore.keyTuple(request.workloadId, request.itemKey))
      if (value == null) {
        throw new IllegalArgumentException(
          s"Missing distributed workload item ${request.workloadId}/${request.itemKey} in table ${request.qualifiedTableName}"
        )
      }

      val item = SerializationSupport.decode[Serializable](value.bytesValue(IgniteWorkloadStore.PayloadColumn))
      val function = SerializationSupport.decode[DistributedFunction[Serializable, Serializable]](request.functionBytes)
      RemoteFunctionJob.notifyExecution(context, item, function, Some(request.itemKey))
      val result = function match {
        case contextual: DistributedContextFunction[Serializable, Serializable] =>
          contextual.apply(context, item)
        case regular =>
          regular.apply(item)
      }
      SerializationSupport.encode(result, "distributed function result")
    }
}

object RemoteFunctionJob {
  private val NotificationPrefix = "[IgniteRemoteCompute]"

  def notifyExecution(
                       context: JobExecutionContext,
                       item: Serializable,
                       function: DistributedFunction[Serializable, Serializable],
                       itemKey: Option[Long] = None
                     ): Unit = {
    val nodeName = Option(context.ignite().name()).getOrElse("unknown-node")
    val itemDescription = item match {
      case batch: SerializedLBFGSBatchRef =>
        s"batch workload=${batch.workloadId} examples=${batch.itemKeys.size} backend=${crf.tensor.Backend.deviceName}"
      case other =>
        s"item=${other.getClass.getName}" + itemKey.fold("")(key => s" key=$key")
    }
    val functionName = function.getClass.getName
    val message =
      s"$NotificationPrefix node=$nodeName function=$functionName $itemDescription time=${java.time.Instant.now()}"

    System.out.println(message)
    System.out.flush()
  }
}

private sealed trait IgniteRuntimeHandle {
  def ignite: Ignite
  def localNode: Option[ClusterNode]
}

private final case class IgniteClientRuntimeHandle(client: IgniteClient) extends IgniteRuntimeHandle {
  override def ignite: Ignite = client
  override def localNode: Option[ClusterNode] = None
}

private final case class IgniteEmbeddedNodeRuntimeHandle(server: IgniteServer) extends IgniteRuntimeHandle {
  override def ignite: Ignite = server.api()
  override def localNode: Option[ClusterNode] =
    ignite.clusterNodes().asScala.find(_.name() == ignite.name())
}

private object IgniteSharedRuntime {
  private val runtimes = mutable.Map.empty[String, IgniteRuntimeHandle]

  def getOrStart(settings: IgniteClusterSettings): IgniteRuntimeHandle =
    synchronized {
      val key = runtimeKey(settings)
      runtimes.getOrElseUpdate(
        key,
        settings.connectionMode match {
          case IgniteConnectionMode.Client       => IgniteClientRuntimeHandle(buildClient(settings))
          case IgniteConnectionMode.EmbeddedNode => IgniteEmbeddedNodeRuntimeHandle(buildEmbeddedNode(settings))
        }
      )
    }

  def shutdown(settings: IgniteClusterSettings): Unit =
    synchronized {
      val key = runtimeKey(settings)
      runtimes.remove(key).foreach(closeRuntime)
    }

  def shutdownAll(): Unit =
    synchronized {
      val current = runtimes.values.toVector
      runtimes.clear()
      current.foreach(closeRuntime)
    }

  private def closeRuntime(runtime: IgniteRuntimeHandle): Unit =
    runtime match {
      case IgniteClientRuntimeHandle(client) =>
        client.close()
      case IgniteEmbeddedNodeRuntimeHandle(server) =>
        server.shutdown()
    }

  private def runtimeKey(settings: IgniteClusterSettings): String =
    settings.connectionMode match {
      case IgniteConnectionMode.Client =>
        s"client|${settings.clientName}|${settings.clientAddresses.sorted.mkString(",")}|${settings.authentication.map(_.username).getOrElse("")}"

      case IgniteConnectionMode.EmbeddedNode =>
        val embedded = settings.embeddedNode
        s"embedded|${embedded.nodeName}|${embedded.configPath.getOrElse("")}|${embedded.nodeFinderAddresses.sorted.mkString(",")}|${embedded.networkPort}|${embedded.restPort}|${embedded.clientConnectorPort}|${embedded.workDir}|${embedded.cleanWorkDirOnStart}"
    }

  private def buildClient(settings: IgniteClusterSettings): IgniteClient = {
    require(settings.clientAddresses.nonEmpty, "Ignite client addresses must not be empty")

    val builder = IgniteClient
      .builder()
      .name(settings.clientName)
      .addresses(settings.clientAddresses*)
      .connectTimeout(settings.connectTimeoutMillis)
      .backgroundReconnectInterval(settings.backgroundReconnectIntervalMillis)
      .heartbeatInterval(settings.heartbeatIntervalMillis)
      .heartbeatTimeout(settings.heartbeatTimeoutMillis)
      .metricsEnabled(settings.metricsEnabled)

    if (settings.operationTimeoutMillis > 0L) {
      builder.operationTimeout(settings.operationTimeoutMillis)
    }

    settings.authentication.foreach { auth =>
      builder.authenticator(
        new BasicAuthenticator.Builder()
          .username(auth.username)
          .password(auth.password)
          .build()
      )
    }

    builder.build()
  }

  private def buildEmbeddedNode(settings: IgniteClusterSettings): IgniteServer = {
    val embedded = settings.embeddedNode
    require(embedded.isConfigured, "Embedded Ignite node settings must define nodeFinderAddresses or configPath")

    IgniteJvmSupport.ensureEmbeddedNodeJvmArgsOrThrow()

    val workDir = Path.of(embedded.workDir).toAbsolutePath.normalize()
    if (embedded.cleanWorkDirOnStart) {
      IgniteEmbeddedNodeSupport.deleteWorkDir(workDir)
    }
    Files.createDirectories(workDir)
    val configPath = IgniteEmbeddedNodeSupport.resolveConfigPath(embedded, workDir)
    val server = IgniteServer
      .builder(embedded.nodeName, configPath, workDir)
      .serviceLoaderClassLoader(Thread.currentThread().getContextClassLoader)
      .build()
    server.start()

    val initializationFailure =
      embedded.clusterInitialization.filter(_.autoInitializeIfNeeded).flatMap { initialization =>
        IgniteEmbeddedNodeSupport.tryAutoInitializeCluster(server, initialization)
      }

    try {
      server.waitForInitAsync().get(embedded.waitForClusterInitTimeoutMillis, TimeUnit.MILLISECONDS)
      server
    } catch {
      case _: TimeoutException =>
        server.shutdown()
        val initContext = initializationFailure match {
          case Some(error) =>
            s" Auto-initialization was attempted and failed with: ${error.getClass.getSimpleName}: ${error.getMessage}"
          case None =>
            embedded.clusterInitialization match {
              case Some(_) => " Auto-initialization was configured but the cluster still did not become active in time."
              case None    => ""
            }
        }
        throw new IllegalStateException(
          s"Timed out after ${embedded.waitForClusterInitTimeoutMillis} ms waiting for embedded Ignite node ${embedded.nodeName} to join an initialized cluster. " +
            s"Configured node finder addresses: ${embedded.nodeFinderAddresses.mkString(", ")}.$initContext",
          initializationFailure.orNull
        )

      case other: Exception =>
        server.shutdown()
        throw new IllegalStateException(
          s"Failed to start embedded Ignite node ${embedded.nodeName} using config ${configPath.toAbsolutePath}",
          other
        )
    }
  }
}

private object IgniteEmbeddedNodeSupport {
  def deleteWorkDir(workDir: Path): Unit = {
    if (!Files.exists(workDir)) return

    val stream = Files.walk(workDir)
    try {
      stream
        .sorted(Comparator.reverseOrder())
        .iterator()
        .asScala
        .foreach(Files.deleteIfExists)
    } finally {
      stream.close()
    }
  }

  def resolveConfigPath(settings: IgniteEmbeddedNodeSettings, workDir: Path): Path =
    settings.configPath match {
      case Some(path) => Path.of(path).toAbsolutePath.normalize()
      case None =>
        val configDir = workDir.resolve("config")
        Files.createDirectories(configDir)
        val configPath = configDir.resolve(s"${safeFileName(settings.nodeName)}.conf")
        Files.writeString(configPath, generatedConfig(settings), StandardCharsets.UTF_8)
        configPath
    }

  def tryAutoInitializeCluster(
                                server: IgniteServer,
                                settings: IgniteClusterInitializationSettings
                              ): Option[Throwable] = {
    require(settings.clusterName.nonEmpty, "Ignite clusterName must not be empty when auto-initialization is enabled")
    require(
      settings.metaStorageNodeNames.nonEmpty,
      "Ignite metaStorageNodeNames must not be empty when auto-initialization is enabled"
    )

    if (waitForClusterInitialization(server, settings.waitBeforeInitMillis)) {
      None
    } else {
      val builder = InitParameters
        .builder()
        .clusterName(settings.clusterName)
        .metaStorageNodeNames(settings.metaStorageNodeNames*)

      val cmgNodeNames =
        if (settings.cmgNodeNames.nonEmpty) settings.cmgNodeNames
        else settings.metaStorageNodeNames

      builder.cmgNodeNames(cmgNodeNames*)
      settings.clusterConfiguration.foreach(builder.clusterConfiguration)

      try {
        server.initCluster(builder.build())
        None
      } catch {
        case error: Throwable => Some(error)
      }
    }
  }

  private def generatedConfig(settings: IgniteEmbeddedNodeSettings): String = {
    require(settings.nodeFinderAddresses.nonEmpty, "Generated embedded Ignite config requires nodeFinderAddresses")

    val nodeFinderEntries =
      settings.nodeFinderAddresses.map(address => "\"" + escapeHocon(address) + "\"").mkString(", ")
    val computeThreadPool =
      settings.computeThreadPoolSize.map(size => s"\n  compute.threadPoolSize = $size").getOrElse("")

    s"""ignite {
       |  network {
       |    port = ${settings.networkPort}
       |    nodeFinder.netClusterNodes = [$nodeFinderEntries]
       |  }
       |  clientConnector {
       |    port = ${settings.clientConnectorPort}
       |  }
       |  rest {
       |    port = ${settings.restPort}
       |  }$computeThreadPool
       |}
       |""".stripMargin
  }

  private def safeFileName(value: String): String =
    value.map {
      case ch if ch.isLetterOrDigit || ch == '-' || ch == '_' => ch
      case _                                                  => '_'
    }

  private def escapeHocon(value: String): String =
    value.replace("\\", "\\\\").replace("\"", "\\\"")

  private def waitForClusterInitialization(server: IgniteServer, timeoutMillis: Long): Boolean = {
    if (timeoutMillis <= 0L) false
    else {
      try {
        server.waitForInitAsync().get(timeoutMillis, TimeUnit.MILLISECONDS)
        true
      } catch {
        case _: TimeoutException => false
      }
    }
  }
}

private object IgniteDeploymentSupport {
  private val deployedKeys = mutable.Set.empty[String]

  def ensureDeployed(settings: IgniteClusterSettings): Unit =
    synchronized {
      val deployment = settings.deployment
      if (!deployment.autoDeploy) return

      val deploymentKey = s"${deployment.unitId}:${deployment.version}:${deployment.archivePath.getOrElse("")}:${deployment.restBaseUrl.getOrElse("")}"
      if (deployedKeys.contains(deploymentKey)) return

      val archivePath = deployment.archivePath.getOrElse {
        throw new IllegalStateException(
          "Ignite autoDeploy is enabled but no deployment archive path was configured"
        )
      }
      val restBaseUrl = deployment.restBaseUrl.getOrElse {
        throw new IllegalStateException(
          "Ignite autoDeploy is enabled but no REST base URL was configured"
        )
      }

      val archive = Path.of(archivePath)
      if (!Files.exists(archive)) {
        throw new IllegalStateException(s"Deployment archive does not exist: ${archive.toAbsolutePath}")
      }

      val boundary = s"----MarkovNetwork3${java.util.UUID.randomUUID().toString.replace("-", "")}"
      val fileBytes = Files.readAllBytes(archive)
      val lineBreak = "\r\n"
      val header =
        s"--$boundary$lineBreak" +
          s"""Content-Disposition: form-data; name="unitContent"; filename="${archive.getFileName.toString}"$lineBreak""" +
          s"Content-Type: application/java-archive$lineBreak$lineBreak"
      val footer = s"$lineBreak--$boundary--$lineBreak"
      val body = header.getBytes(StandardCharsets.UTF_8) ++ fileBytes ++ footer.getBytes(StandardCharsets.UTF_8)

      val deployUrl =
        s"${restBaseUrl.stripSuffix("/")}/management/v1/deployment/units/" +
          s"${urlEncode(deployment.unitId)}/${urlEncode(deployment.version)}?deployMode=${urlEncode(deployment.deployMode)}"

      val requestBuilder = HttpRequest
        .newBuilder(URI.create(deployUrl))
        .header("Content-Type", s"multipart/form-data; boundary=$boundary")
        .POST(HttpRequest.BodyPublishers.ofByteArray(body))

      settings.authentication.foreach { auth =>
        val token = Base64.getEncoder.encodeToString(s"${auth.username}:${auth.password}".getBytes(StandardCharsets.UTF_8))
        requestBuilder.header("Authorization", s"Basic $token")
      }

      val response = HttpClient.newHttpClient().send(requestBuilder.build(), HttpResponse.BodyHandlers.ofString())
      response.statusCode() match {
        case 200 | 201 | 202 | 409 =>
          deployedKeys += deploymentKey
        case status =>
          throw new IllegalStateException(
            s"Ignite deployment upload failed with HTTP $status for $deployUrl: ${response.body()}"
          )
      }
    }

  private def urlEncode(value: String): String =
    java.net.URLEncoder.encode(value, StandardCharsets.UTF_8).replace("+", "%20")
}

private[distributed] object IgniteWorkloadStore {
  val WorkloadIdColumn = "WORKLOAD_ID"
  val ItemKeyColumn = "ITEM_KEY"
  val PayloadColumn = "PAYLOAD"

  def ensureTable(ignite: Ignite, settings: IgniteWorkloadTableSettings): String = {
    val qualifiedName = QualifiedName.of(settings.schemaName, settings.tableName)
    val table =
      Option(ignite.tables().table(qualifiedName)).orElse {
        if (!settings.autoCreate) {
          throw new IllegalStateException(
            s"Distributed workload table ${qualifiedName.toCanonicalForm} does not exist and autoCreate is disabled"
          )
        }

        if (!settings.schemaName.equalsIgnoreCase(QualifiedName.DEFAULT_SCHEMA_NAME)) {
          ignite.sql().executeScript(s"CREATE SCHEMA IF NOT EXISTS ${sqlIdentifier(settings.schemaName)}")
        }

        ignite.sql().executeScript(
          s"""CREATE TABLE IF NOT EXISTS ${qualifiedTableName(settings)} (
             |  $WorkloadIdColumn VARCHAR NOT NULL,
             |  $ItemKeyColumn BIGINT NOT NULL,
             |  $PayloadColumn VARBINARY NOT NULL,
             |  PRIMARY KEY ($WorkloadIdColumn, $ItemKeyColumn)
             |)""".stripMargin
        )
        Option(ignite.tables().table(qualifiedName))
      }.getOrElse {
        throw new IllegalStateException(
          s"Distributed workload table ${qualifiedName.toCanonicalForm} could not be opened after creation"
        )
      }

    table.qualifiedName().toCanonicalForm
  }

  def putItems(
                ignite: Ignite,
                tableName: String,
                workloadId: String,
                entries: Iterator[(Long, Array[Byte])],
                batchSize: Int
              ): Unit = {
    val table = requiredTable(ignite, tableName)
    val view = table.keyValueView()
    val batch = new java.util.LinkedHashMap[Tuple, Tuple]()

    def writeBatch(): Unit = {
      var attempt = 0
      var written = false
      while (!written) {
        try {
          // Repeating these upserts is safe: workload keys and payloads are unchanged.
          view.putAll(null, batch)
          written = true
        } catch {
          case error: org.apache.ignite.tx.TransactionException
            if attempt < 4 && (error.isInstanceOf[org.apache.ignite.tx.MismatchingTransactionOutcomeException] ||
              Option(error.getMessage).exists(_.contains("Primary replica has expired"))) =>
            attempt += 1
            scala.Console.err.println(s"[Ignite upload] Transaction commit failed; retry $attempt/4 " +
              s"for ${batch.size()} workload records: ${error.getMessage}")
            Thread.sleep(500L * (1L << (attempt - 1)))
        }
      }
    }

    entries.foreach { case (key, payload) =>
      batch.put(keyTuple(workloadId, key), valueTuple(payload))
      if (batch.size() >= math.max(1, batchSize)) {
        writeBatch()
        batch.clear()
      }
    }

    if (!batch.isEmpty) {
      writeBatch()
    }
  }

  def deleteWorkload(
                      ignite: Ignite,
                      tableName: String,
                      workloadId: String,
                      keys: Seq[Long],
                      batchSize: Int
                    ): Unit = {
    if (keys.isEmpty) return

    val table = requiredTable(ignite, tableName)
    val view = table.keyValueView()
    val batch = new java.util.ArrayList[Tuple](math.max(1, batchSize))

    def removeBatch(): Unit = {
      var attempt = 0
      var removed = false
      while (!removed) {
        try {
          // Removing these workload-specific keys again is safe if an earlier commit succeeded.
          view.removeAll(null, batch)
          removed = true
        } catch {
          case error: org.apache.ignite.tx.TransactionException
            if attempt < 4 && (error.isInstanceOf[org.apache.ignite.tx.MismatchingTransactionOutcomeException] ||
              Option(error.getMessage).exists(message =>
                message.contains("Primary replica has expired") || message.contains("IGN-PLACEMENTDRIVER-1"))) =>
            attempt += 1
            scala.Console.err.println(s"[Ignite cleanup] retry $attempt/4 for ${batch.size()} records: ${error.getMessage}")
            Thread.sleep(500L * (1L << (attempt - 1)))
        }
      }
    }

    keys.foreach { key =>
      batch.add(keyTuple(workloadId, key))
      if (batch.size() >= math.max(1, batchSize)) {
        removeBatch()
        batch.clear()
      }
    }

    if (!batch.isEmpty) {
      removeBatch()
    }
  }

  def keyTuple(workloadId: String, itemKey: Long): Tuple =
    Tuple
      .create(2)
      .set(WorkloadIdColumn, workloadId)
      .set(ItemKeyColumn, itemKey)

  private def valueTuple(payload: Array[Byte]): Tuple =
    Tuple.create(1).set(PayloadColumn, payload)

  private def requiredTable(ignite: Ignite, tableName: String) =
    Option(ignite.tables().table(QualifiedName.parse(tableName))).getOrElse {
      throw new IllegalStateException(s"Distributed workload table $tableName does not exist")
    }

  private def qualifiedTableName(settings: IgniteWorkloadTableSettings): String =
    s"${sqlIdentifier(settings.schemaName)}.${sqlIdentifier(settings.tableName)}"

  private def sqlIdentifier(value: String): String =
    if (value.forall(ch => ch.isLetterOrDigit || ch == '_')) value
    else "\"" + value.replace("\"", "\"\"") + "\""
}

private object IgniteComputeSupport {
  def remoteFunctionJobDescriptor(
                                  settings: IgniteClusterSettings,
                                  jobClass: Class[? <: ComputeJob[Array[Byte], Array[Byte]]] = classOf[RemoteFunctionJob]
                                ): JobDescriptor[Array[Byte], Array[Byte]] = {
    val builder = JobDescriptor
      .builder[Array[Byte], Array[Byte]](jobClass)
      .options(JobExecutionOptions.DEFAULT)
      .argumentMarshaller(ByteArrayWireMarshaller)
      .resultMarshaller(ByteArrayWireMarshaller)
      .resultClass(classOf[Array[Byte]])

    if (settings.deployment.shouldUseDeploymentUnit(settings.connectionMode)) {
      val deployment = settings.deployment
      require(deployment.unitId.nonEmpty, "Ignite deployment unit id must not be empty")
      require(deployment.version.nonEmpty, "Ignite deployment unit version must not be empty")
      builder.units(new DeploymentUnit(deployment.unitId, deployment.version))
    }

    builder.build()
  }

  def remoteJobTarget(
                       runtime: IgniteRuntimeHandle,
                       settings: IgniteClusterSettings,
                       tableName: String,
                       workloadId: String,
                       itemKey: Long
                     ): JobTarget =
    settings.resolvedComputePlacement match {
      case IgniteComputePlacement.Auto =>
        throw new IllegalStateException("Ignite compute placement must be resolved before execution")

      case IgniteComputePlacement.Colocated =>
        JobTarget.colocated(QualifiedName.parse(tableName), IgniteWorkloadStore.keyTuple(workloadId, itemKey))

      case IgniteComputePlacement.LocalNode =>
        JobTarget.node(
          runtime.localNode.getOrElse {
            throw new IllegalStateException(
              "Ignite local-node compute placement requires an embedded Ignite node runtime"
            )
          }
        )
    }
}

private object ByteArrayWireMarshaller extends Marshaller[Array[Byte], Array[Byte]] with Serializable {
  override def marshal(value: Array[Byte]): Array[Byte] =
    if (value == null) throw new UnsupportedObjectTypeMarshallingException("Cannot marshal null byte-array wire payload")
    else value

  override def unmarshal(raw: Array[Byte]): Array[Byte] =
    if (raw == null) throw new UnsupportedObjectTypeMarshallingException("Cannot unmarshal null byte-array wire payload")
    else raw
}

private[distributed] object SerializationSupport {
  def sizeOf(value: Serializable): Int =
    encode(value, "serializable value").length

  def encode(value: Serializable, role: String = "serializable value"): Array[Byte] = {
    val buffer = new ByteArrayOutputStream()
    val stream = new ObjectOutputStream(buffer)
    try {
      stream.writeObject(value)
      stream.flush()
      buffer.toByteArray
    } catch {
      case error: NotSerializableException =>
        throw new IllegalArgumentException(
          s"$role is not serializable for distributed execution: ${error.getMessage}",
          error
        )
      case error: InvalidClassException =>
        throw new IllegalArgumentException(
          s"$role has an incompatible serialized form for distributed execution: ${error.getMessage}",
          error
        )
      case error: IOException =>
        throw new IllegalArgumentException(
          s"$role could not be serialized for distributed execution: ${error.getMessage}",
          error
        )
    } finally {
      stream.close()
    }
  }

  def decode[A](bytes: Array[Byte]): A = {
    val buffer = new ByteArrayInputStream(bytes)
    val stream = new ContextObjectInputStream(buffer)
    try stream.readObject().asInstanceOf[A]
    finally stream.close()
  }
}

private final class ContextObjectInputStream(input: InputStream) extends ObjectInputStream(input) {
  override protected def resolveClass(desc: ObjectStreamClass): Class[?] = {
    val loader = Thread.currentThread().getContextClassLoader
    try Class.forName(desc.getName, false, loader)
    catch {
      case _: ClassNotFoundException => super.resolveClass(desc)
    }
  }
}
