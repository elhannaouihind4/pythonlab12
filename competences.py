import numpy as np

np.random.seed(42)
notes = np.random.randint(5, 21, size=(10, 5))
notes[2, 1] = 4
notes[5, 3] = 3
notes[8, 2] = 2
noms = np.array(['Alice', 'Bob', 'Charlie', 'Diana', 'Eve', 'Frank', 'Grace', 'Henry', 'Iris', 'John'])
epreuves = np.array(['Maths', 'Physique', 'Chimie', 'Bio', 'Info'])


print("DATASET COMPLET")

print(f"Shape : {notes.shape}")
print(f"Noms étudiants : {noms}")
print(f"Épreuves : {epreuves}")
print("\nNotes :")
print(notes)


print("STATISTIQUES")

print("→ GLOBALES :")
print(f"  Moyenne : {notes.mean():.2f}/20")
print(f"  Médiane : {np.median(notes):.2f}/20")
print(f"  Écart-type : {notes.std():.2f}")
print(f"  Min : {notes.min()}/20, Max : {notes.max()}/20")
print(f"  Taux de réussite (>10) : {(notes > 10).mean()*100:.1f}%")

moyennes_etudiants = notes.mean(axis=1)
print("\n→ PAR ÉTUDIANT :")
print(f"  Shape : {moyennes_etudiants.shape}")
print(f"  Moyennes : {moyennes_etudiants.round(2)}")

moyennes_epreuves = notes.mean(axis=0)
ecarts_epreuves = notes.std(axis=0)
taux_reussite_epreuves = (notes > 10).mean(axis=0) * 100
print("\n→ PAR ÉPREUVE :")
print(f"  Shape : {moyennes_epreuves.shape}")
print(f"  Moyennes : {moyennes_epreuves.round(2)}")
print(f"  Écarts-types : {ecarts_epreuves.round(2)}")
print(f"  Taux réussite : {taux_reussite_epreuves.round(1)}%")


print("TOP PERFORMERS")

top3_indices = np.argsort(moyennes_etudiants)[-3:][::-1]
print("Top 3 étudiants :")
for i, idx in enumerate(top3_indices, 1):
    print(f"  {i}. {noms[idx]} : {moyennes_etudiants[idx]:.2f}/20")

seuil_moyenne = notes.mean()
etudiants_sup = noms[moyennes_etudiants > seuil_moyenne]
print(f"\nÉtudiants > moyenne globale ({seuil_moyenne:.2f}) : {etudiants_sup}")


print("ÉPREUVES CRITIQUES")

epreuve_difficile_idx = moyennes_epreuves.argmin()
print(f"Épreuve la plus difficile : {epreuves[epreuve_difficile_idx]} ({moyennes_epreuves[epreuve_difficile_idx]:.2f}/20)")

seuil_echec = 10
taux_echec = (notes < seuil_echec).mean(axis=0) * 100
epreuves_critiques = epreuves[taux_echec > 30]
print(f"Épreuves avec >30% d'échec : {epreuves_critiques}")
print(f"Taux d'échec par épreuve : {taux_echec.round(1)}%")


print("FILTRAGE CONDITIONNEL")

masque_echecs = (notes < 10).sum(axis=1) >= 2
etudiants_echecs = noms[masque_echecs]
print(f"Étudiants avec ≥2 notes < 10/20 : {etudiants_echecs}")

masque_excellents = (notes >= 15).all(axis=1)
etudiants_excellents = noms[masque_excellents]
print(f"Étudiants excellents (≥15 partout) : {etudiants_excellents}")

masque_risque = (moyennes_etudiants < 10) | (notes.min(axis=1) < 5)
etudiants_risque = noms[masque_risque]
print(f"Étudiants à risque : {etudiants_risque}")

masque_bourse = (moyennes_etudiants > 12) & (notes.min(axis=1) >= 8)
etudiants_bourse = noms[masque_bourse]
print(f"Étudiants éligibles bourse : {etudiants_bourse}")


print("ENRICHISSEMENT DU DATASET")

moyennes_col = moyennes_etudiants.reshape(-1, 1)
ecart_type_col = notes.std(axis=1).reshape(-1, 1)
min_col = notes.min(axis=1).reshape(-1, 1)
max_col = notes.max(axis=1).reshape(-1, 1)

notes_etendues = np.hstack([
    notes,
    moyennes_col,
    ecart_type_col,
    min_col,
    max_col
])

nouvelles_colonnes = np.concatenate([
    epreuves,
    ['Moyenne', 'Ecart-Type', 'Min', 'Max']
])

print("Dataset enrichi :")
print(f"Shape : {notes_etendues.shape}")
print("Colonnes :", nouvelles_colonnes)
print("\nAperçu (3 premières lignes) :")
print(notes_etendues[:3].round(2))

nouvel_etudiant = np.array([[14, 16, 12, 18, 15, 15.0, 2.0, 12, 18]])
notes_completes = np.vstack([notes_etendues, nouvel_etudiant])
noms_complets = np.append(noms, 'Kevin')

print(f"\nAprès ajout d'un étudiant :")
print(f"Shape : {notes_completes.shape}")
print(f"Dernier étudiant ({noms_complets[-1]}) : {notes_completes[-1]}")


print("SYNTHÈSE")

print("\nTableau des épreuves :")
for i, epreuve in enumerate(epreuves):
    print(f"  {epreuve:10} : {moyennes_epreuves[i]:5.2f}/20 ± {ecarts_epreuves[i]:4.2f} (réussite: {taux_reussite_epreuves[i]:5.1f}%)")

print("\nClassement final :")
classement = np.argsort(moyennes_etudiants)[::-1]
for rang, idx in enumerate(classement, 1):
    mention = " Bourse" if idx in np.where(masque_bourse)[0] else ""
    risque = " Risque" if idx in np.where(masque_risque)[0] else ""
    print(f"  {rang:2}. {noms[idx]:10} : {moyennes_etudiants[idx]:5.2f}/20 {mention} {risque}")



