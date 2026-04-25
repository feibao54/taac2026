class UnifiedTokenizer:
    def __init__(self):
        self.sep_token = "[SEP]"

    def encode(self, user_features, item_features, behavior_seq, context):
        tokens = []

        # user feature tokens
        for k, v in user_features.items():
            tokens.append(f"user_{k}:{v}")

        tokens.append(self.sep_token)

        # behavior sequence tokens
        for item in behavior_seq:
            tokens.append(f"seq_item:{item}")

        tokens.append(self.sep_token)

        # item feature tokens
        for k, v in item_features.items():
            tokens.append(f"item_{k}:{v}")

        tokens.append(self.sep_token)

        # context tokens
        for k, v in context.items():
            tokens.append(f"context_{k}:{v}")

        return tokens


if __name__ == "__main__":
    tokenizer = UnifiedTokenizer()

    sample = tokenizer.encode(
        user_features={"age": 25, "gender": "M"},
        item_features={"category": "book"},
        behavior_seq=[101, 102, 103],
        context={"time": "night"}
    )

    print(sample)