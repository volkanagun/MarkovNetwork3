package crf.distributed

import java.lang.management.ManagementFactory
import scala.jdk.CollectionConverters.*

object IgniteJvmSupport {
  private val RequiredOpenPackages = Seq(
    "java.base/java.lang",
    "java.base/java.lang.invoke",
    "java.base/java.lang.reflect",
    "java.base/java.io",
    "java.base/java.nio",
    "java.base/java.math",
    "java.base/java.util",
    "java.base/java.time",
    "java.base/jdk.internal.misc",
    "java.base/jdk.internal.access",
    "java.base/sun.nio.ch"
  )

  private val RequiredSystemProperties = Seq(
    "-Dio.netty.tryReflectionSetAccessible=true"
  )

  def ensureEmbeddedNodeJvmArgsOrThrow(): Unit = {
    val args = normalizedInputArguments
    val missingOpens = RequiredOpenPackages.filterNot(pkg => args.contains(s"--add-opens=$pkg=ALL-UNNAMED"))
    val missingProperties = RequiredSystemProperties.filterNot(args.contains)

    if (missingOpens.nonEmpty || missingProperties.nonEmpty) {
      val requiredFlags =
        (RequiredOpenPackages.map(pkg => s"--add-opens=$pkg=ALL-UNNAMED") ++ RequiredSystemProperties).mkString("\n  ")
      val missingFlags =
        (missingOpens.map(pkg => s"--add-opens=$pkg=ALL-UNNAMED") ++ missingProperties).mkString("\n  ")

      throw new IllegalStateException(
        "Apache Ignite embedded-node mode requires additional JVM options before the distributed runtime can start.\n" +
          s"Current runtime is Java ${System.getProperty("java.version")}.\n" +
          s"Missing JVM options:\n  $missingFlags\n\n" +
          "Add these JVM options to the run configuration that launches this process:\n  " +
          requiredFlags +
          "\n\nThe repo defaults are in .mvn/jvm.config and .run/DemoDistributedArbitraryCRF.run.xml."
      )
    }
  }

  private def normalizedInputArguments: Set[String] = {
    val raw = ManagementFactory.getRuntimeMXBean.getInputArguments.asScala.toVector
    val normalized = scala.collection.mutable.ArrayBuffer.empty[String]
    var index = 0

    while (index < raw.length) {
      val current = raw(index)
      if (current == "--add-opens" && index + 1 < raw.length) {
        normalized += s"--add-opens=${raw(index + 1)}"
        index += 2
      } else {
        normalized += current
        index += 1
      }
    }

    normalized.toSet
  }
}
