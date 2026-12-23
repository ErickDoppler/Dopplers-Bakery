// The files of output\ the user liked (kept in output\liked.txt), and what "Prune output" may remove of a results list.
#pragma once
#include <string>
#include <vector>

namespace likes {
bool isLiked(const std::string& path);
void setLiked(const std::string& path, bool liked);
// Of the files in a results list, those a prune removes: the ones not liked, each with the .txt written next to it (a video's prompt).
std::vector<std::string> prunable(const std::vector<std::string>& listed);
}
