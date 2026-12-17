// SPDX-FileCopyrightText: 2026 ARMSX2 Contributors
// SPDX-License-Identifier: GPL-3.0+

#include "AutoPlace/Trials.h"

#include "common/FileSystem.h"
#include "common/Path.h"

#include "fmt/format.h"

#include <cmath>
#include <cstdlib>
#include <sstream>

namespace AutoPlace
{
	void Trials::Reset(const std::string& file, const std::string& key)
	{
		m_levers.clear();
		m_file = file;
		m_key = key;
		m_note.clear();
		m_slow = false;
		m_bad = m_good = m_frames = 0;
		m_sum = 0.0;
		m_trial = -1;
		m_half = 0;
		m_unsaved = 0;
		m_changed = false;
	}

	int Trials::AddLever(const char* name)
	{
		Lever l;
		l.name = name;
		// Saved lines: "<key>\t<lever>\t<verdict>\t<sessions>\t<pairs>\t<sum>\t<sumsq>".
		if (!m_file.empty())
		{
			if (std::optional<std::string> text = FileSystem::ReadFileToString(m_file.c_str()))
			{
				std::istringstream in(*text);
				std::string line;
				while (std::getline(in, line))
				{
					std::istringstream f(line);
					std::string key, lever;
					int verdict = -1, sessions = 0;
					u32 pairs = 0;
					double sum = 0.0, sumsq = 0.0;
					if (!std::getline(f, key, '\t') || !std::getline(f, lever, '\t') || key != m_key || lever != l.name)
						continue;
					if (!(f >> verdict >> sessions >> pairs >> sum >> sumsq))
						continue;
					l.verdict = (verdict == 0 || verdict == 1) ? verdict : -1;
					l.sessions = sessions;
					l.pairs = pairs;
					l.sum = sum;
					l.sumsq = sumsq;
				}
			}
		}
		if (l.verdict >= 0 && ++l.sessions > kExpireSessions)
		{
			l.verdict = -1; // tried again
			l.sessions = 0;
			l.pairs = 0;
			l.sum = l.sumsq = 0.0;
		}
		m_levers.push_back(std::move(l));
		m_unsaved++;
		return static_cast<int>(m_levers.size()) - 1;
	}

	void Trials::Save()
	{
		m_unsaved = 0;
		if (m_file.empty())
			return;
		std::string out;
		if (std::optional<std::string> text = FileSystem::ReadFileToString(m_file.c_str()))
		{
			std::istringstream in(*text);
			std::string line;
			while (std::getline(in, line))
				if (!line.empty() && line.compare(0, m_key.size() + 1, m_key + "\t") != 0)
					out += line + "\n";
		}
		for (const Lever& l : m_levers)
			out += fmt::format("{}\t{}\t{}\t{}\t{}\t{:.6f}\t{:.6f}\n", m_key, l.name, l.verdict, l.sessions, l.pairs, l.sum, l.sumsq);
		FileSystem::EnsureDirectoryExists(std::string(Path::GetDirectory(m_file)).c_str(), true);
		FileSystem::WriteStringToFile(m_file.c_str(), out);
	}

	void Trials::SetAll(bool slow)
	{
		for (Lever& l : m_levers)
		{
			const int want = (slow && l.verdict >= 0) ? l.verdict : 0;
			if (l.now != want)
			{
				l.now = want;
				m_changed = true;
			}
		}
	}

	void Trials::StartTrial()
	{
		m_trial = -1;
		for (int i = 0; i < Levers(); i++)
		{
			Lever& l = m_levers[i];
			if (l.verdict >= 0)
				continue;
			m_trial = i;
			m_half = 0;
			const int first = (l.pairs % 2 == 0) ? 0 : 1; // the order turns round every pair, across sessions too
			m_pair = l.pairs;
			m_changed |= (l.now != first);
			l.now = first;
			return;
		}
	}

	void Trials::AddPair(Lever& l, double base_ms, double chal_ms)
	{
		const double d = chal_ms / base_ms - 1.0;
		l.pairs++;
		l.sum += d;
		l.sumsq += d * d;
		const double k = static_cast<double>(l.pairs);
		const double mu = l.sum / k;
		const double var = (l.pairs > 1) ? std::max(0.0, (l.sumsq - k * mu * mu) / (k - 1.0)) : 0.0;
		const double t = mu / std::max(std::sqrt(var / k), 1e-9);
		int verdict = -1;
		if (l.pairs >= 6 && t < -3.5 && mu < -0.015)
			verdict = 1;
		else if ((l.pairs >= 6 && t > 3.5) || (l.pairs >= 20 && t > -1.0 && mu > -0.0075) || l.pairs >= 60)
			verdict = 0;
		if (verdict >= 0)
		{
			l.verdict = verdict;
			l.sessions = 0;
			m_note = fmt::format("auto trial {}: challenger {:+.1f}% over {} pairs (t {:.1f}) -> {}", l.name, mu * 100.0,
				l.pairs, t, verdict ? "challenger" : "default");
			Save();
		}
		else if (++m_unsaved >= 5)
		{
			Save();
		}
		if (verdict < 0 && l.pairs % 10 == 0)
			m_note = fmt::format("auto trial {}: {} pairs, challenger {:+.1f}% (t {:.1f})", l.name, l.pairs, mu * 100.0, t);
	}

	void Trials::EndWindow(double mean, double screen_ms)
	{
		const bool behind = mean > screen_ms * 1.06;
		const bool keeping = mean < screen_ms * 1.02;

		if (m_trial >= 0)
		{
			Lever& l = m_levers[m_trial];
			const int which = l.now;
			// A default window that keeps up: the scene went light. The challenger keeping up is its win, not a reason
			// to stop (it was the earlier rule's blind spot: the most useful choice ended its own trial).
			if (which == 0)
			{
				m_bad = behind ? m_bad + 1 : 0;
				m_good = keeping ? m_good + 1 : 0;
			}
			if (m_half == 0)
			{
				m_first = mean;
				m_half = 1;
			}
			else
			{
				const double base_ms = (which == 0) ? mean : m_first;
				const double chal_ms = (which == 0) ? m_first : mean;
				if (base_ms >= screen_ms * 1.02)
					AddPair(l, base_ms, chal_ms);
				m_half = 0;
				m_pair++;
			}
			if (l.verdict >= 0)
			{
				SetAll(true);
				StartTrial();
				return;
			}
			if (m_good >= 5)
			{
				m_slow = false;
				m_trial = -1;
				m_half = 0;
				SetAll(false);
				m_note = "auto: frames keep up with the screen, default settings";
				if (m_unsaved)
					Save();
				return;
			}
			// Next window: the other choice within a pair; a new pair starts with the order turned round.
			const int next = (m_half == 1) ? 1 - which : ((m_pair % 2 == 0) ? 0 : 1);
			m_changed |= (l.now != next);
			l.now = next;
			return;
		}

		m_bad = behind ? m_bad + 1 : 0;
		m_good = keeping ? m_good + 1 : 0;
		if (!m_slow && m_bad >= 3)
		{
			m_slow = true;
			SetAll(true);
			StartTrial();
			m_note = fmt::format("auto: frames behind the screen ({:.2f} ms vs {:.2f}), slow-scene settings{}", mean, screen_ms,
				m_trial >= 0 ? fmt::format(", trying {} ({} pairs so far)", m_levers[m_trial].name, m_levers[m_trial].pairs) :
							   std::string());
		}
		else if (m_slow && m_good >= 5)
		{
			m_slow = false;
			SetAll(false);
			m_note = "auto: frames keep up with the screen, default settings";
		}
	}

	bool Trials::OnFrame(double frame_ms, double screen_ms)
	{
		m_changed = false;
		m_note.clear();
		if (m_levers.empty())
			return false;
		if (++m_frames > kSettle)
			m_sum += frame_ms;
		if (m_frames >= kWindow)
		{
			const double mean = m_sum / (kWindow - kSettle);
			m_frames = 0;
			m_sum = 0.0;
			EndWindow(mean, screen_ms);
		}
		return m_changed;
	}
} // namespace AutoPlace
