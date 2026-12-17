import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


class ItemRecommender:

    def fit(self, ratings, restaurant_ids):

        self.restaurant_ids = sorted(
            restaurant_ids
        )

        self.global_mean = float(
            ratings["rating"].mean()
        )

        self.matrix = ratings.pivot(
            index="user_id",
            columns="restaurant_id",
            values="rating"
        ).reindex(
            columns=self.restaurant_ids
        )

        # User means learned from known ratings
        self.user_means = self.matrix.mean(
            axis=1
        )

        # Mean-centre every user's ratings
        centered = self.matrix.sub(
            self.user_means,
            axis=0
        )

        # Unrated entries become zero
        centered = centered.fillna(0)

        # Item-item cosine similarity
        similarities = cosine_similarity(
            centered.to_numpy().T
        )

        self.similarity = pd.DataFrame(
            similarities,
            index=self.restaurant_ids,
            columns=self.restaurant_ids
        )

        return self


    def predict(self, user_id, restaurant_id):

        # Cold-start user
        if user_id not in self.user_means.index:
            return self.global_mean

        user_mean = float(
            self.user_means.loc[user_id]
        )

        rated = self.matrix.loc[
            user_id
        ].dropna()

        if restaurant_id not in self.similarity.index:
            return user_mean

        neighbours = []

        for rid, rating in rated.items():

            if rid == restaurant_id:
                continue

            similarity = float(
                self.similarity.loc[
                    restaurant_id, rid
                ]
            )

            if similarity > 0:

                neighbours.append((
                    int(rid),
                    similarity,
                    float(rating) - user_mean
                ))

        # Highest similarity first.
        # Break ties by smaller restaurant ID.
        neighbours.sort(
            key=lambda x: (-x[1], x[0])
        )

        neighbours = neighbours[:10]

        if not neighbours:
            return user_mean

        numerator = sum(
            similarity * centered_rating

            for _, similarity, centered_rating
            in neighbours
        )

        denominator = sum(
            abs(similarity)

            for _, similarity, _
            in neighbours
        )

        return user_mean + (
            numerator / denominator
        )


    def recommend(self, user_id, top_n=5):

        if user_id in self.matrix.index:

            rated = set(
                self.matrix.loc[user_id]
                .dropna().index
            )

        else:
            rated = set()

        predictions = []

        for restaurant_id in self.restaurant_ids:

            if restaurant_id in rated:
                continue

            rating = self.predict(
                user_id, restaurant_id
            )

            predictions.append((
                int(restaurant_id),
                round(float(rating), 6)
            ))

        # Compare predictions after rounding
        # to six decimals, then break ties by ID.
        predictions.sort(
            key=lambda x: (-x[1], x[0])
        )

        return predictions[:top_n]


def evaluate_recommender(ratings):

    assert not ratings.duplicated(
        ["user_id", "restaurant_id"]
    ).any()

    users = ratings["user_id"].nunique()

    restaurant_ids = sorted(
        ratings["restaurant_id"].unique()
    )

    items = len(restaurant_ids)

    sparsity = 1 - (
        len(ratings) / (users * items)
    )

    # Random 80/20 rating split
    train, test = train_test_split(
        ratings,
        test_size=0.2,
        random_state=42
    )

    recommender = ItemRecommender().fit(
        train,
        restaurant_ids
    )

    actual = test["rating"].to_numpy()

    baseline_predictions = np.full(
        len(test),
        recommender.global_mean
    )

    predictions = np.array([
        recommender.predict(
            row.user_id,
            row.restaurant_id
        )
        for row in test.itertuples(index=False)
    ])

    baseline_rmse = float(np.sqrt(
        np.mean(
            (actual - baseline_predictions) ** 2
        )
    ))

    item_rmse = float(np.sqrt(
        np.mean(
            (actual - predictions) ** 2
        )
    ))

    comparison = pd.DataFrame([
        {
            "Model": "Global mean",
            "Test RMSE": baseline_rmse
        },
        {
            "Model": "Item-based filtering",
            "Test RMSE": item_rmse
        }
    ])

    # Refit on ALL ratings for final recommendations
    final_recommender = ItemRecommender().fit(
        ratings,
        restaurant_ids
    )

    recommendations = []

    for user_id in [1, 2, 3]:

        top_five = final_recommender.recommend(
            user_id, top_n=5
        )

        already_rated = set(
            ratings.loc[
                ratings["user_id"] == user_id,
                "restaurant_id"
            ]
        )

        assert len(top_five) == 5

        assert all(
            rid not in already_rated
            for rid, _ in top_five
        )

        for rank, (rid, rating) in enumerate(
            top_five, start=1
        ):

            recommendations.append({
                "User ID": user_id,
                "Rank": rank,
                "Restaurant ID": rid,
                "Predicted rating": rating
            })

    recommendations = pd.DataFrame(
        recommendations
    )

    return (
        sparsity,
        comparison,
        recommendations
    )