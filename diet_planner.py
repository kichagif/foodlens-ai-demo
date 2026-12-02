"""FoodLens Smart Meal Planner — general balanced-meal ideas, not medical advice."""
from __future__ import annotations
import random
import streamlit as st

# Extend this catalogue over time. It intentionally spans multiple cuisines and food groups.
FOODS = [
    # name, meal, cuisine, type, dairy_free, allergens, budget, ingredients/description
    ("Oats with banana and nuts", "Breakfast", "Global", "Vegetarian", True, "nuts", "Low", "Oats, banana, nuts or seeds"),
    ("Idli with sambar", "Breakfast", "South Indian", "Vegetarian", True, "", "Low", "Steamed idli, lentil-vegetable sambar"),
    ("Vegetable upma", "Breakfast", "South Indian", "Vegetarian", True, "gluten", "Low", "Semolina, vegetables, spices"),
    ("Avocado toast", "Breakfast", "Western", "Vegetarian", True, "gluten", "Medium", "Whole-grain toast, avocado"),
    ("Greek yogurt with fruit", "Breakfast", "Mediterranean", "Vegetarian", False, "dairy", "Medium", "Yogurt, seasonal fruit, seeds"),
    ("Egg and vegetable wrap", "Breakfast", "Global", "Egg", True, "eggs,gluten", "Medium", "Egg, vegetables, whole-wheat wrap"),
    ("Poha with peas", "Breakfast", "Indian", "Vegetarian", True, "", "Low", "Flattened rice, peas, peanuts optional"),
    ("Chia pudding with berries", "Breakfast", "Global", "Vegetarian", True, "", "Medium", "Chia seeds, milk or plant drink, berries"),
    ("Whole-grain pancakes with fruit", "Breakfast", "Western", "Vegetarian", False, "gluten,dairy,eggs", "Medium", "Pancakes, fruit, yogurt optional"),
    ("Tofu scramble with toast", "Breakfast", "Global", "Vegan", True, "soy,gluten", "Medium", "Tofu, vegetables, toast"),
    ("Rice, dal and vegetable poriyal", "Lunch", "South Indian", "Vegetarian", True, "", "Low", "Rice, lentils, seasonal vegetables"),
    ("Chickpea and quinoa bowl", "Lunch", "Global", "Vegan", True, "", "Medium", "Chickpeas, quinoa, vegetables"),
    ("Grilled chicken with rice and greens", "Lunch", "Global", "Non-vegetarian", True, "", "Medium", "Chicken, rice, leafy vegetables"),
    ("Paneer and vegetable roti", "Lunch", "North Indian", "Vegetarian", False, "dairy,gluten", "Medium", "Paneer, vegetables, whole-wheat roti"),
    ("Salmon with potatoes and salad", "Lunch", "European", "Non-vegetarian", True, "fish", "High", "Salmon, potatoes, salad"),
    ("Lentil soup with whole-grain bread", "Lunch", "Mediterranean", "Vegan", True, "gluten", "Low", "Lentils, vegetables, bread"),
    ("Sushi rice bowl with tofu", "Lunch", "Japanese-inspired", "Vegan", True, "soy", "Medium", "Rice, tofu, cucumber, carrot"),
    ("Bean burrito bowl", "Lunch", "Mexican-inspired", "Vegan", True, "", "Medium", "Beans, rice, salsa, vegetables"),
    ("Turkey or hummus sandwich", "Lunch", "Western", "Flexible", True, "gluten", "Medium", "Turkey or hummus, whole-grain bread, salad"),
    ("Falafel with couscous and salad", "Lunch", "Middle Eastern", "Vegan", True, "gluten,sesame", "Medium", "Chickpea falafel, couscous, salad"),
    ("Seasonal fruit with roasted chana", "Snack", "Indian", "Vegan", True, "", "Low", "Fresh fruit, roasted chickpeas"),
    ("Hummus with carrot and cucumber", "Snack", "Middle Eastern", "Vegan", True, "sesame", "Low", "Hummus, vegetable sticks"),
    ("Yogurt with seeds", "Snack", "Global", "Vegetarian", False, "dairy", "Low", "Plain yogurt, seeds"),
    ("Boiled eggs and fruit", "Snack", "Global", "Egg", True, "eggs", "Low", "Eggs, seasonal fruit"),
    ("Peanut butter toast", "Snack", "Western", "Vegetarian", True, "peanuts,gluten", "Low", "Peanut butter, whole-grain toast"),
    ("Edamame", "Snack", "Japanese", "Vegan", True, "soy", "Medium", "Steamed edamame"),
    ("Trail mix", "Snack", "Global", "Vegan", True, "nuts", "Medium", "Nuts, seeds, dried fruit"),
    ("Cheese and whole-grain crackers", "Snack", "European", "Vegetarian", False, "dairy,gluten", "Medium", "Cheese, crackers"),
    ("Vegetable pulao with raita", "Dinner", "Indian", "Vegetarian", False, "dairy", "Low", "Rice, vegetables, yogurt raita"),
    ("Tofu and vegetable stir-fry", "Dinner", "East Asian", "Vegan", True, "soy", "Medium", "Tofu, mixed vegetables, rice"),
    ("Chicken and vegetable soup", "Dinner", "Global", "Non-vegetarian", True, "", "Medium", "Chicken, vegetables, broth"),
    ("Whole-wheat pasta with tomato and beans", "Dinner", "Italian-inspired", "Vegan", True, "gluten", "Medium", "Pasta, tomato sauce, beans"),
    ("Fish curry with rice", "Dinner", "Kerala", "Non-vegetarian", True, "fish", "Medium", "Fish curry, rice, vegetables"),
    ("Vegetable and bean chilli", "Dinner", "Mexican-inspired", "Vegan", True, "", "Low", "Beans, tomatoes, vegetables"),
    ("Chickpea curry with roti", "Dinner", "Indian", "Vegan", True, "gluten", "Low", "Chickpeas, tomato curry, roti"),
    ("Baked potato with beans", "Dinner", "Western", "Vegan", True, "", "Low", "Potato, beans, vegetables"),
    ("Omelette with roasted vegetables", "Dinner", "Mediterranean", "Egg", True, "eggs", "Low", "Eggs, vegetables, side grain"),
    ("Beef or mushroom rice bowl", "Dinner", "East Asian", "Flexible", True, "soy", "Medium", "Beef or mushrooms, rice, vegetables"),
    ("Shrimp and vegetable noodles", "Dinner", "East Asian", "Non-vegetarian", True, "shellfish,gluten", "High", "Shrimp, noodles, vegetables"),
]
MEALS = ["Breakfast", "Lunch", "Snack", "Dinner"]


def _food_allowed(item, diet, dairy_free, avoid, budget, cuisines):
    name, meal, cuisine, kind, is_df, allergens, price, desc = item
    if diet == "Vegetarian" and kind not in ("Vegetarian", "Vegan"): return False
    if diet == "Vegan" and kind != "Vegan": return False
    if diet == "Egg-inclusive vegetarian" and kind not in ("Vegetarian", "Vegan", "Egg"): return False
    if dairy_free and not is_df: return False
    if set(x.strip().lower() for x in avoid if x.strip()) & set(allergens.split(",")): return False
    # Low-cost means genuinely low-cost items only; do not silently include medium/high-cost dishes.
    if budget == "Low-cost" and price != "Low": return False
    if cuisines and "Any / mixed" not in cuisines and cuisine not in cuisines: return False
    return True


def render_diet_planner():
    st.markdown("## 🌍 Smart 7-day meal planner")
    st.write("Build a flexible meal routine from a growing international food catalogue. This planner offers balanced meal ideas; it does not prescribe calorie targets, weight-loss plans, or medical diets.")
    with st.container(border=True):
        st.markdown("### 1 · Your preferences")
        c1, c2, c3 = st.columns(3)
        age_band = c1.selectbox("Age range", ["Under 18", "18–30", "31–50", "51+"])
        diet = c2.selectbox("Food pattern", ["No restriction", "Vegetarian", "Vegan", "Egg-inclusive vegetarian"])
        purpose = c3.selectbox("Main focus", ["Everyday balanced eating", "Sports and active days", "More plant-based meals", "Simple family-friendly meals"])
        c4, c5, c6 = st.columns(3)
        dairy_free = c4.checkbox("Dairy-free")
        budget = c5.selectbox("Budget preference", ["Low-cost", "Flexible", "No budget filter"])
        avoid_text = c6.text_input("Allergies / foods to avoid", placeholder="e.g. peanuts, dairy, shellfish")
        cuisine_opts = sorted({x[2] for x in FOODS})
        cuisines = st.multiselect("Cuisine preferences", ["Any / mixed"] + cuisine_opts, default=["Any / mixed"])
        dislikes = st.text_input("Disliked ingredients or dishes", placeholder="e.g. tofu, mushrooms")
        st.caption("For anyone under 18, meal needs vary with growth and activity. The app avoids weight-based targets; ask a parent/guardian and qualified health professional for individual dietary needs, especially with allergies or medical conditions.")
    avoid = [x.strip().lower() for x in avoid_text.split(",") if x.strip()]
    dislike_terms = [x.strip().lower() for x in dislikes.split(",") if x.strip()]
    # Apply safety/preferences first. Cuisine is treated as a preference, not a hard
    # blocker: many cuisines do not have enough entries for every meal category yet.
    compatible = [x for x in FOODS if _food_allowed(x, diet, dairy_free, avoid, budget, [])
                  and not any(term in x[0].lower() or term in x[7].lower() for term in dislike_terms)]
    preferred_cuisines = [c for c in cuisines if c != "Any / mixed"]
    by_meal = {}
    fallback_meals = []
    for meal in MEALS:
        all_options = [x for x in compatible if x[1] == meal]
        preferred = ([x for x in all_options if x[2] in preferred_cuisines]
                     if preferred_cuisines else all_options)
        # Keep the chosen cuisine dominant, but fill gaps with other compatible cuisines.
        # This avoids false "not enough" errors for cuisines with a small catalogue.
        if len(preferred) < 2 and preferred_cuisines:
            fallback_meals.append(meal)
            preferred = preferred + [x for x in all_options if x not in preferred]
        by_meal[meal] = preferred
    missing = [m for m, arr in by_meal.items() if not arr]
    if missing:
        st.warning("There aren't enough foods matching all your dietary restrictions for: " + ", ".join(missing) + ". Try widening your food pattern or removing a non-allergy dislike. Never ignore an allergy.")
        return
    if fallback_meals:
        st.info("Your selected cuisine has fewer options in the starter catalogue for " + ", ".join(fallback_meals) + ". We've added other compatible cuisines for those meals so your 7-day plan can still be completed.")

    # Clear a previously generated plan whenever any preference changes, so old dishes
    # (for example medium-cost foods) cannot remain after selecting Low-cost.
    filter_signature = (age_band, diet, purpose, dairy_free, budget, tuple(sorted(avoid)),
                       tuple(sorted(preferred_cuisines)), tuple(sorted(dislike_terms)))
    if st.session_state.get("diet_plan_filters") != filter_signature:
        st.session_state.diet_plan = None
        st.session_state.diet_plan_filters = filter_signature
    if "diet_plan" not in st.session_state:
        st.session_state.diet_plan = None
    if st.button("✨ Generate my 7-day plan", type="primary", use_container_width=True):
        rng = random.Random()
        plan = []
        for day in range(7):
            row = {}
            for m in MEALS:
                options = by_meal[m]
                if preferred_cuisines:
                    preferred_options = [x for x in options if x[2] in preferred_cuisines]
                    # Prefer selected cuisine when it has options; use fallback only when needed.
                    pool = preferred_options if preferred_options else options
                else:
                    pool = options
                row[m] = rng.choice(pool)
            plan.append(row)
        st.session_state.diet_plan = plan
    plan = st.session_state.diet_plan
    if plan:
        st.markdown("### 2 · Your editable weekly plan")
        st.caption(f"Focus: {purpose} · Age range: {age_band}. These are meal ideas, not fixed portions or a prescribed diet.")
        for day_idx, row in enumerate(plan):
            with st.container(border=True):
                st.markdown(f"**Day {day_idx + 1}**")
                cols = st.columns(2)
                for meal_idx, meal in enumerate(MEALS):
                    with cols[meal_idx % 2]:
                        current = row[meal]
                        label = f"{current[0]}  ·  {current[2]}"
                        st.markdown(f"**{meal}**")
                        st.write(label)
                        with st.expander(f"Replace {meal.lower()}"):
                            st.selectbox("Reason for replacement", ["Not available", "Over budget", "I dislike this", "I want more variety"], key=f"reason_{day_idx}_{meal}")
                            alternatives = [x for x in by_meal[meal] if x[0] != current[0]]
                            options = [x[0] for x in alternatives]
                            if options:
                                selected = st.selectbox("Similar alternatives", options, key=f"replace_{day_idx}_{meal}")
                                chosen = next(x for x in alternatives if x[0] == selected)
                                st.caption(chosen[7] + f" · {chosen[6]} cost band")
                                if st.button("Use this alternative", key=f"use_{day_idx}_{meal}"):
                                    plan[day_idx][meal] = chosen
                                    st.session_state.diet_plan = plan
                                    st.rerun()
                            else:
                                st.info("No other matching option. Widen your preferences to see alternatives.")
        shopping = sorted({x[7] for row in plan for x in row.values()})
        st.markdown("### 3 · Weekly ingredient overview")
        st.write(" · ".join(shopping))
        st.download_button("Download 7-day plan (CSV)",
            "Day,Meal,Dish,Cuisine,Ingredients\n" + "\n".join(
                f"Day {i+1},{m},{row[m][0]},{row[m][2]},{row[m][7]}" for i,row in enumerate(plan) for m in MEALS),
            "foodlens_7_day_meal_plan.csv", "text/csv", use_container_width=True)
    with st.expander("About the food catalogue"):
        st.write(f"The starter catalogue currently contains {len(FOODS)} meal ideas across {len({x[2] for x in FOODS})} cuisine labels and four meal categories. It is designed to be extended; it does not yet contain every dish worldwide. Always check ingredient labels and cross-contamination information for allergies.")
