#pragma once
#include <vector>
#include <unordered_map>
#include <iosfwd>

using namespace std;

class Helper
{
private:
    std::vector<char> vocab;

    [[nodiscard]] bool searchVocab(char c) const;

    void populateVocab(const std::vector<char> &encodingPool);

    [[nodiscard]] int characterKeyLookup(char c) const;

public:
    explicit Helper(const std::vector<char> &encodingPool);
    // getter to get the encoding pool of everything that we plan to encode on.
    [[nodiscard]] std::vector<int> getEncodedList() const;

    [[nodiscard]] std::vector<int> encoder(const std::string &input_text) const;
    // this works fine.
    [[nodiscard]] std::vector<char> decoder(const std::vector<int> &indices) const;
    std::vector<std::unordered_map<char, int>> encodingKeyPairs;

    void inspect();

    [[nodiscard]] char decodePosition(int index) const;

    [[nodiscard]] size_t vocab_size() const;

    friend ostream &operator<<(ostream &, const Helper &helper);
};
