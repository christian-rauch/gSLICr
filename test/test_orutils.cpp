// Copyright 2014-2015 Isis Innovation Limited and the authors of gSLICr

#include <type_traits>

#include <gtest/gtest.h>

#include "gSLICr_Lib/gSLICr_defines.h"
#include "gSLICr_Lib/objects/gSLICr_spixel_info.h"

using namespace gSLICr;

// trivial types can be used in CUDA shared memory and be cleared by memset
TEST(Vector, TrivialTypes)
{
	EXPECT_TRUE(std::is_trivial<Vector2i>::value);
	EXPECT_TRUE(std::is_trivial<Vector2f>::value);
	EXPECT_TRUE(std::is_trivial<Vector3f>::value);
	EXPECT_TRUE(std::is_trivial<Vector4f>::value);
	EXPECT_TRUE(std::is_trivial<Vector4u>::value);
	EXPECT_TRUE(std::is_trivial<ORUtils::Vector6<float>>::value);
	EXPECT_TRUE(std::is_trivial<gSLICr::objects::spixel_info>::value);
}

TEST(Vector2, DivideAssignScalar)
{
	Vector2f v(4.0f, -6.0f);
	v /= 2.0f;
	EXPECT_FLOAT_EQ(v.x, 2.0f);
	EXPECT_FLOAT_EQ(v.y, -3.0f);
}

TEST(Vector2, DivideAssignByZeroKeepsValue)
{
	Vector2f v(4.0f, -6.0f);
	v /= 0.0f;
	EXPECT_FLOAT_EQ(v.x, 4.0f);
	EXPECT_FLOAT_EQ(v.y, -6.0f);
}

TEST(Vector4, ArithmeticAssign)
{
	Vector4f v(1, 2, 3, 4);
	v += Vector4f(1, 1, 1, 1);
	EXPECT_EQ(v, Vector4f(2, 3, 4, 5));
	v /= 2.0f;
	EXPECT_EQ(v, Vector4f(1, 1.5f, 2, 2.5f));
}

template<int S> static ORUtils::VectorX<float, S> make_vectorx(float start)
{
	ORUtils::VectorX<float, S> v;
	for (int i = 0; i < S; i++) v[i] = start + i;
	return v;
}

TEST(VectorX, ScalarMultiplyAssign)
{
	ORUtils::VectorX<float, 5> v = make_vectorx<5>(1);
	ORUtils::VectorX<float, 5>& r = (v *= 2.0f);
	EXPECT_EQ(&r, &v);
	for (int i = 0; i < 5; i++) EXPECT_FLOAT_EQ(v[i], 2.0f * (1 + i));
}

TEST(VectorX, VectorMultiplyAssign)
{
	ORUtils::VectorX<float, 5> v = make_vectorx<5>(1);
	ORUtils::VectorX<float, 5>& r = (v *= make_vectorx<5>(2));
	EXPECT_EQ(&r, &v);
	for (int i = 0; i < 5; i++) EXPECT_FLOAT_EQ(v[i], (1.0f + i) * (2.0f + i));
}

TEST(VectorX, ScalarDivideAssign)
{
	ORUtils::VectorX<float, 5> v = make_vectorx<5>(1);
	ORUtils::VectorX<float, 5>& r = (v /= 4.0f);
	EXPECT_EQ(&r, &v);
	for (int i = 0; i < 5; i++) EXPECT_FLOAT_EQ(v[i], (1.0f + i) / 4.0f);
}

TEST(VectorX, VectorDivideAssign)
{
	ORUtils::VectorX<float, 5> v = make_vectorx<5>(1);
	ORUtils::VectorX<float, 5>& r = (v /= make_vectorx<5>(2));
	EXPECT_EQ(&r, &v);
	for (int i = 0; i < 5; i++) EXPECT_FLOAT_EQ(v[i], (1.0f + i) / (2.0f + i));
}

TEST(VectorX, AddAssign)
{
	ORUtils::VectorX<float, 5> v = make_vectorx<5>(1);
	ORUtils::VectorX<float, 5>& r = (v += make_vectorx<5>(10));
	EXPECT_EQ(&r, &v);
	for (int i = 0; i < 5; i++) EXPECT_FLOAT_EQ(v[i], 11.0f + 2 * i);
}

TEST(VectorX, SubtractAssign)
{
	ORUtils::VectorX<float, 5> v = make_vectorx<5>(1);
	ORUtils::VectorX<float, 5>& r = (v -= make_vectorx<5>(10));
	EXPECT_EQ(&r, &v);
	for (int i = 0; i < 5; i++) EXPECT_FLOAT_EQ(v[i], -9.0f);
}

TEST(MemoryBlock, ClearCPU)
{
	ORUtils::MemoryBlock<Vector4u> block(64, true, false);
	Vector4u* data = block.GetData(MEMORYDEVICE_CPU);

	for (int i = 0; i < 64; i++) EXPECT_EQ(data[i], Vector4u(0, 0, 0, 0));

	block.Clear(7);
	for (int i = 0; i < 64; i++) EXPECT_EQ(data[i], Vector4u(7, 7, 7, 7));
}

TEST(Image, ClearCPU)
{
	ORUtils::Image<Vector4f> img(Vector2i(8, 4), true, false);
	EXPECT_EQ(img.noDims, Vector2i(8, 4));
	EXPECT_EQ(img.dataSize, 32u);

	const Vector4f* data = img.GetData(MEMORYDEVICE_CPU);
	for (int i = 0; i < 32; i++) EXPECT_EQ(data[i], Vector4f(0.0f));
}
