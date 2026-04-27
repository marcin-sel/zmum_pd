# Praca domowa – Implementacja i analiza algorytmów Boostingu dla regresji

Twoim zadaniem jest implementacja oraz eksperymentalna analiza dwóch metod boostingu dla problemów regresji:

1. **AdaBoost**
2. **Gradient Boosting**

W obu implementacjach należy uwzględnić parametr `learning_rate`.

---

## Wymagania implementacyjne

- **AdaBoost:**
  Na wykładzie podana była wersja algorytmu dla klasyfikacji. Aby zmienić ją dla regresji, należy obliczać eps_k = sum_i(w_i * r_i), gdzie `r_i` to znormalizowany błąd próbki.

  W klasycznej wersji AdaBoost (podanej na wykładzie) nie występuje jawny parametr `learning_rate`, ale można go wprowadzić modyfikując aktualizację wag próbek. W tej pracy przyjmij następującą modyfikację: `learning_rate` jako wykładnik przy aktualizacji wag próbki (punkt 6 algorytmu AdaBoost z wykładu):

  w_i = w_i * beta_k ** (learning_rate * (1 - r_i)).

- **Gradient Boosting:**
  Parametr `gamma_m` skaluje wkład pojedynczego drzewa w predykcję. Na wykładzie podano, aby wybrać go jako optymalny (tak zwany line search). W praktycznych implementacjach zaleca się, aby dla ustabilizowania uczenia po znalezieniu tej optymalnej wartości, pomnożyć ją jeszcze przez `learning_rate` < 1, co umożliwia kontrolę nad tempem uczenia i redukcję ryzyka przeuczenia.

  Aby wykonać line search użyj metody "golden-section search" (pol. metoda złotego podziału) która jest bezgradientowa. Użyj implementacji załączonej w pliku `goldenSectionSearch.py`.

---

## Zadania

1. **Implementacja modeli:**
   - Zaimplementuj własne wersje obu algorytmów w Python. Osoby chcące rozwiązać zadanie w innym języku powinny wcześniej skonsultować to z prowadzącym. Użyj drzew decyzyjnych (max_depth = 2) jako bazowych modeli (sklearn.tree.DecisionTreeRegressor).
   - Upewnij się, że parametr `learning_rate` wpływa w sposób istotny na działanie algorytmu:
     - W AdaBoost – poprzez modyfikację aktualizacji wag próbek;
	 - W Gradient Boosting – poprzez skalowanie wkładu każdego drzewa.
   - Nie używaj gotowej implementacji AdaBoostRegressor ani GradientBoostingRegressor.

2. **Wybór zbiorów danych:**
   - Wybierz **dwa różne zbiory danych** dla zadania regresji, które znacznie różnią się pod względem rozmiaru – albo liczby obserwacji, albo liczby cech.
   - Zbiory muszą reprezentować różne "rzędy wielkości":
     - Jeden zbiór niewielki (np. kilkaset obserwacji, kilka cech),
     - Drugi – duży (np. kilkadziesiąt tysięcy obserwacji lub więcej cech).
   - Ważne, aby zbiory nie były do siebie zbliżone pod względem struktury, co pozwoli na lepszą analizę skalowania algorytmów.
   - Rozważamy jedynie zbiory bez braków danych -- jeśli interesuje Cię jakiś zbiór z brakami, możesz je zaimputować w dowolny sposób.
   - Na początku analizy dokonaj podziału zbioru na train (70%) / test (30%) i trzymaj się tego przez całą analizę.

3. **Eksperymentalna analiza:**
   - Przeprowadź eksperymenty, badając wpływ poniższych parametrów na jakość predykcji (MSE na zbiorze testowym) oraz na czas uczenia i predykcji:
     - `learning_rate`
     - liczba drzew
   - Dla każdego ze zbiorów danych wykonaj serię eksperymentów, w których zmieniasz powyższe parametry, a następnie porównaj wyniki obu metod.
   - Zaprezentuj wyniki w formie wykresów i tabel, a następnie omów, jak zmiany parametrów wpływają na dokładność modelu oraz wydajność obliczeniową.

---

## Forma oddania pracy
Pracę należy przygotować w postaci notatnika Jupyter Notebook

---

## Kryteria oceny

- **Poprawność implementacji modeli oraz logiczne użycie parametru `learning_rate`:** 4 pkt
- **Jakość i zakres przeprowadzonych eksperymentów:** 3 pkt
- **Analiza wyników oraz trafność wniosków:** 2 pkt
- **Czytelność kodu i prezentacja raportu (wykresy, tabele, opis):** 1 pkt
