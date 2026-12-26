// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Defs.h"
#include "common/Assertions.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

/// The sources on one page, newest first: FastList's order and its stable indexes, in one cache line.
///
/// A texture is put into the list of every page it covers and taken out of all of them again, so what counts is how many
/// lines of memory one page costs. FastList needs three: its head, its elements and its stack of free indexes. Here the
/// first three elements lie in the list itself, the unused fields of element 0 hold the rest, and free elements are
/// chained through their own `next`. The lists of neighbouring pages are neighbours in memory.
///
/// Element 0 is the ring's anchor, as in FastList. The index of an erased element may be handed out again at once, and its
/// `next` no longer leads on: step past an element before erasing it.
template <class T>
class alignas(64) GSPageList
{
	struct Node
	{
		T* data; // of m_near[0]: the nodes on the heap once there are more than fit here
		u16 next;
		u16 prev;
		u16 free; // of m_near[0]: the first free element, 0 when full
		u16 count; // of m_near[0]: how many are in the list; of the heap's element 0: its size
	};
	static constexpr u16 NEAR = 4;
	Node m_near[NEAR];

	__forceinline Node* Nodes() { return m_near[0].data ? reinterpret_cast<Node*>(m_near[0].data) : m_near; }
	__forceinline const Node* Nodes() const { return m_near[0].data ? reinterpret_cast<const Node*>(m_near[0].data) : m_near; }

	void Init()
	{
		std::memset(m_near, 0, sizeof(m_near));
		for (u16 i = 1; i < NEAR; i++)
			m_near[i].next = (i + 1 < NEAR) ? i + 1 : 0;
		m_near[0].free = 1;
	}

	__noinline void Grow()
	{
		Node* const old = Nodes();
		const bool on_heap = old != m_near;
		const u32 size = on_heap ? old[0].count : NEAR;
		if (size == USHRT_MAX)
			pxFailRel("GSPageList: too many sources on a page.");
		const u32 new_size = std::min<u32>(size * 2, USHRT_MAX);
		Node* const nodes = static_cast<Node*>(std::malloc(new_size * sizeof(Node)));
		if (!nodes)
			pxFailRel("GSPageList: out of memory.");
		std::memcpy(nodes, old, size * sizeof(Node));
		for (u32 i = size; i < new_size; i++)
			nodes[i] = {nullptr, static_cast<u16>(i + 1 < new_size ? i + 1 : 0), 0, 0, 0};
		nodes[0].count = static_cast<u16>(new_size);
		if (on_heap)
			std::free(old);
		m_near[0].data = reinterpret_cast<T*>(nodes);
		m_near[0].free = static_cast<u16>(size);
	}

	static __forceinline void LinkFront(Node* n, u16 index)
	{
		const u16 first = n[0].next;
		n[index].prev = 0;
		n[index].next = first;
		n[first].prev = index;
		n[0].next = index;
	}

	static __forceinline void Unlink(Node* n, u16 index)
	{
		const u16 next = n[index].next, prev = n[index].prev;
		n[prev].next = next;
		n[next].prev = prev;
	}

public:
	class Iterator
	{
		const GSPageList* m_list;
		u16 m_index;

	public:
		__forceinline Iterator(const GSPageList* list, u16 index) : m_list(list), m_index(index) {}
		__forceinline bool operator!=(const Iterator& other) const { return m_index != other.m_index; }
		__forceinline bool operator==(const Iterator& other) const { return m_index == other.m_index; }
		__forceinline Iterator& operator++()
		{
			m_index = m_list->Nodes()[m_index].next;
			return *this;
		}
		__forceinline T* operator*() const { return m_list->Nodes()[m_index].data; }
		__forceinline u16 Index() const { return m_index; }
	};

	GSPageList() { Init(); }
	~GSPageList() { std::free(m_near[0].data); }
	GSPageList(const GSPageList&) = delete;
	GSPageList& operator=(const GSPageList&) = delete;

	void clear()
	{
		std::free(m_near[0].data);
		Init();
	}

	__forceinline bool empty() const { return m_near[0].count == 0; }
	__forceinline Iterator begin() const { return Iterator(this, Nodes()[0].next); }
	__forceinline Iterator end() const { return Iterator(this, 0); }

	__forceinline u16 InsertFront(T* data)
	{
		if (m_near[0].free == 0) [[unlikely]]
			Grow();
		Node* const n = Nodes();
		const u16 index = m_near[0].free;
		m_near[0].free = n[index].next;
		m_near[0].count++;
		n[index].data = data;
		LinkFront(n, index);
		return index;
	}

	__forceinline void EraseIndex(u16 index)
	{
		Node* const n = Nodes();
		Unlink(n, index);
		n[index].next = m_near[0].free;
		m_near[0].free = index;
		m_near[0].count--;
	}

	__forceinline void MoveFront(u16 index)
	{
		Node* const n = Nodes();
		if (n[0].next == index)
			return;
		Unlink(n, index);
		LinkFront(n, index);
	}
};
