#include "iostream"
#include "./helper.hpp"

using namespace std;

bool Helper::searchVocab(const char c) const {
    bool found = false;
    for (const char i : vocab)
    {
        if (i == c)
        {
            found = true;
            break;
        }
    }

    return found;
}

void Helper::populateVocab(const std::vector<char> &encodingPool)
{
    for (char i : encodingPool)
    {
        if (const bool check = searchVocab(i); !(check))
        {
            vocab.push_back(i);
        }
    }
}

int Helper::characterKeyLookup(const char c) const {
    for (int i = 0; i < vocab.size(); ++i)
    {
        if (vocab[i] == c)
        {
            return i;
        }
    }
    return -1; // not found
}

Helper::Helper(const std::vector<char> &encodingPool)
{
    populateVocab(encodingPool);
    // okay so we have this array of characters based on their position first let's encode them.
    encodingKeyPairs.resize(encodingPool.size()); // resize

    for (size_t i = 0; i < encodingPool.size(); i++)
    {
        int key = characterKeyLookup(encodingPool[i]);
        // key value
        encodingKeyPairs[i][encodingPool[i]] = key;
    }
}

std::vector<int> Helper::getEncodedList() const {
    std::vector<int> newList;
    newList.reserve(encodingKeyPairs.size());

    for (const auto & encodingKeyPair : encodingKeyPairs)
    {
        for (const auto &[fst, snd] : encodingKeyPair)
        {
            newList.push_back(snd);
        }
    }

    return newList;
}

std::vector<int> Helper::encoder(const std::string &input_text) const {
    // let's iterate on what we have and we will check for the encoded dict.
    std::vector<int> indices;
    indices.reserve(input_text.length());

    for (size_t i = 0; i < input_text.length(); i++)
    {
        // let's just do a linear search here. It's just a encoder/decoder does not matter much.
        const char key = input_text[i];
        bool found = false;

        for (const auto & encodingKeyPair : encodingKeyPairs)
        {
            for (const auto &[fst, snd] : encodingKeyPair)
            {
                if (fst == key)
                {
                    found = true;
                    indices.push_back(snd);
                    break;
                }
            }
            if (found)
                break;
        }
        if (!found)
        {
            throw std::invalid_argument(std::string("Character is not in the training vocabulary: '") + key + "'");
        }
    }

    return indices;
}

std::vector<char> Helper::decoder(const std::vector<int> &indices) const {
    std::vector<char> decoded;
    decoded.reserve(indices.size());
    for (const int indice : indices)
    {
        bool found = false;
        char key;
        for (const auto & encodingKeyPair : encodingKeyPairs)
        {
            for (const auto &[fst, snd] : encodingKeyPair)
            {
                if (snd == indice)
                {
                    found = true;
                    key = fst;
                    break;
                }
            }
            if (found)
                break;
        }

        // if should find as long as we feed it with something in vocab
        // please never mind my skills in this lang this is my first time learning it.
        // I might do things in the wrong way!

        if (found)
        {
            decoded.push_back(key);
        }
    }
    return decoded;
}

void Helper::inspect()
{
    for (auto & encodingKeyPair : encodingKeyPairs)
    {
        for (const auto &[key, value] : encodingKeyPair)
        {
            std::cout << key << ": " << value << "\n";
        }
    }
}

char Helper::decodePosition(const int index) const {
    if (index < 0 || index >= vocab.size())
    {
        throw std::out_of_range("Invalid vocabulary index");
    }

    return vocab[index];
}

size_t Helper::vocab_size() const {
    return vocab.size();
}

ostream& operator<<(ostream& out, const Helper& helper)
{
    std::vector<std::unordered_map<char, int>> paris = helper.encodingKeyPairs;

    for (auto & pari : paris)
    {
        for (const auto &[key, value]: pari)
        {
            out << key << ": " << value << "\n";
        }
    }

    return out;
};