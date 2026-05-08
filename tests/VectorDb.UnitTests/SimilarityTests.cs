using VectorDb.Similarity;

namespace VectorDb.UnitTests;

public class SimilarityTests
{
    private readonly CosineSimilarity _cosine = new();
    private readonly EuclideanDistance _euclidean = new();

    // -------------------------------------------------------------------------
    // CosineSimilarity
    // -------------------------------------------------------------------------

    [Fact]
    public void Cosine_IdenticalVectors_ReturnsOne()
    {
        var v = new float[] { 1f, 2f, 3f };
        var result = _cosine.Compute(v, v);
        Assert.Equal(1f, result, precision: 5);
    }

    [Fact]
    public void Cosine_OrthogonalVectors_ReturnsZero()
    {
        // [1, 0] and [0, 1] are perpendicular — dot product is 0
        var a = new float[] { 1f, 0f };
        var b = new float[] { 0f, 1f };
        var result = _cosine.Compute(a, b);
        Assert.Equal(0f, result, precision: 5);
    }

    [Fact]
    public void Cosine_OppositeVectors_ReturnsNegativeOne()
    {
        // [1, 0] and [-1, 0] point in exactly opposite directions
        var a = new float[] { 1f, 0f };
        var b = new float[] { -1f, 0f };
        var result = _cosine.Compute(a, b);
        Assert.Equal(-1f, result, precision: 5);
    }

    [Fact]
    public void Cosine_ZeroVector_ReturnsZeroNotNaN()
    {
        // A zero vector has no direction; result must be 0f, not NaN or an exception
        var zero = new float[] { 0f, 0f, 0f };
        var normal = new float[] { 1f, 0f, 0f };

        var resultA = _cosine.Compute(zero, normal);
        var resultB = _cosine.Compute(normal, zero);
        var resultBoth = _cosine.Compute(zero, zero);

        Assert.Equal(0f, resultA);
        Assert.Equal(0f, resultB);
        Assert.Equal(0f, resultBoth);
        Assert.False(float.IsNaN(resultA));
        Assert.False(float.IsNaN(resultB));
        Assert.False(float.IsNaN(resultBoth));
    }

    [Fact]
    public void Cosine_HigherIsBetter_IsTrue()
    {
        Assert.True(_cosine.HigherIsBetter);
    }

    [Fact]
    public void Cosine_KnownAngle_ReturnsCorrectValue()
    {
        // [1, 1] vs [1, 0]: angle is 45°, cos(45°) ≈ 0.7071
        var a = new float[] { 1f, 1f };
        var b = new float[] { 1f, 0f };
        var result = _cosine.Compute(a, b);
        Assert.Equal(MathF.Sqrt(2f) / 2f, result, precision: 5);
    }

    // -------------------------------------------------------------------------
    // EuclideanDistance
    // -------------------------------------------------------------------------

    [Fact]
    public void Euclidean_IdenticalVectors_ReturnsZero()
    {
        var v = new float[] { 3f, 4f, 5f };
        var result = _euclidean.Compute(v, v);
        Assert.Equal(0f, result, precision: 5);
    }

    [Fact]
    public void Euclidean_KnownDistance_ReturnsCorrectValue()
    {
        // [0, 0] to [3, 4]: classic 3-4-5 right triangle, distance = 5
        var origin = new float[] { 0f, 0f };
        var point = new float[] { 3f, 4f };
        var result = _euclidean.Compute(origin, point);
        Assert.Equal(5f, result, precision: 5);
    }

    [Fact]
    public void Euclidean_HigherIsBetter_IsFalse()
    {
        Assert.False(_euclidean.HigherIsBetter);
    }

    [Fact]
    public void Euclidean_TriangleInequality_Holds()
    {
        // d(A, C) <= d(A, B) + d(B, C) must hold for any valid distance metric
        var a = new float[] { 0f, 0f };
        var b = new float[] { 1f, 0f };
        var c = new float[] { 2f, 1f };

        float dAB = _euclidean.Compute(a, b);
        float dBC = _euclidean.Compute(b, c);
        float dAC = _euclidean.Compute(a, c);

        Assert.True(dAC <= dAB + dBC + 1e-5f,
            $"Triangle inequality violated: d(A,C)={dAC} > d(A,B)+d(B,C)={dAB + dBC}");
    }

    [Fact]
    public void Euclidean_Symmetry_Holds()
    {
        // d(A, B) == d(B, A)
        var a = new float[] { 1f, 2f, 3f };
        var b = new float[] { 4f, 5f, 6f };
        Assert.Equal(_euclidean.Compute(a, b), _euclidean.Compute(b, a), precision: 5);
    }
}
