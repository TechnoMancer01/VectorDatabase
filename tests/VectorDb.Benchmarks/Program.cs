using BenchmarkDotNet.Running;

// Run in Release mode only:
//   dotnet run --project tests/VectorDb.Benchmarks -c Release
BenchmarkRunner.Run<SearchBenchmarks>(args: args);
