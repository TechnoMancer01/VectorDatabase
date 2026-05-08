# Vector Database — Agent Instructions

This file governs how AI agents and contributors should approach this project.
Adjust any section to override defaults before asking an agent to implement that part.

---

## Project Overview

Build a vector database in C# that can store and search vector embeddings.
Embedding generation may be mocked. Search uses similarity search.
The project must include automated testing and be compiled via GitHub Actions.


**Target framework:** .NET 8  
**Language:** C# 12  
**Test framework:** xUnit  
**Benchmarking:** BenchmarkDotNet  

---

## Solution Structure

```
VectorDatabase/
├── src/
│   └── VectorDb/
│       ├── Models/
│       │   ├── VectorEntry.cs
│       │   └── SearchResult.cs
│       ├── Similarity/
│       │   ├── ISimilarityMetric.cs
│       │   ├── CosineSimilarity.cs
│       │   └── EuclideanDistance.cs
│       ├── Index/
│       │   ├── IVectorIndex.cs
│       │   ├── FlatIndex.cs
│       │   └── HnswIndex.cs
│       ├── Storage/
│       │   ├── IVectorStore.cs
│       │   └── BinaryFileVectorStore.cs
│       └── VectorDatabase.cs
├── tests/
│   ├── VectorDb.UnitTests/
│   │   ├── SimilarityTests.cs
│   │   ├── FlatIndexTests.cs
│   │   ├── HnswIndexTests.cs
│   │   └── PersistenceTests.cs
│   ├── VectorDb.IntegrationTests/
│   │   └── EndToEndTests.cs
│   └── VectorDb.Benchmarks/
│       └── SearchBenchmarks.cs
├── .github/
│   └── workflows/
│       └── ci.yml
└── VectorDatabase.sln
```

All projects target `net8.0`. Use `dotnet new` commands to scaffold unless told otherwise.

---

## Commit Guidelines

- Do NOT include "Generated with Claude Code" or similar notes in commit messages
- Commit messages should be clear, concise, and descriptive
- Use the imperative mood in commit messages (e.g., "Add feature" not "Added feature")
- No need for co-author attribution to Claude

## Code Style Guidelines

### General Principles
- Maintain clean, readable, and consistent code
- Follow the Home Assistant code style guidelines
- Keep methods small and focused on a single task
- Use type hints where appropriate
- Write unit tests for new functionality

### Comments
- Write comments in English only
- Add comments only when necessary to explain complex logic
- Don't comment obvious code
- Use docstrings for classes and public methods

### Naming Conventions
- Use descriptive names for classes, methods, and variables
- Follow Python naming conventions:
  - snake_case for methods and variables
  - CamelCase for classes
  - UPPER_CASE for constants