# ParkEye — Parking Intelligent avec Reconnaissance des Plaques Tunisiennes

Application Python (CustomTkinter) qui détecte les véhicules par caméra en temps réel (OpenCV + YOLOv8), lit automatiquement leur plaque d'immatriculation tunisienne (`<série> تونس <numéro>`) et gère le pointage complet (Entrée, Sortie, Durée, Tarification).

Projet réalisé dans le cadre de la **2ème année BTP Informatique de Gestion**.

## Fonctionnalités principales

- **Détection en direct par caméra (OpenCV + YOLOv8)** : ouverture de la webcam, capture d'image instantanée (`Capturer`), détection de véhicule avec rectangle de suivi.
- **Reconnaissance des plaques tunisiennes (`license_plate.pt` + OpenCV + EasyOCR)** :
  - Localisation et extraction de la zone de plaque (aperçu en direct).
  - Amélioration d'image (niveaux de gris, CLAHE, netteté, séparation de zones).
  - Affichage formaté (`153 تونس 3217`) et lecteur multi-votes (`PlateVoter`).
- **Pointage automatique & manuel (SQLite)** :
  - **Entrée** : vérification anti-doublon, contrôle de capacité et vérification Liste Noire.
  - **Sortie** : correspondance automatique (avec tolérance d'1 chiffre erroné), calcul de durée et tarification TND.

## Ajouts & Fonctionnalités avancées

- **Gestion Abonnés / VIP & Liste Noire** : accès gratuit automatique pour les VIP/Employés et blocage avec alerte pour la Liste Noire.
- **Simulation de Barrière Automatique** : ouverture automatique animée (5s) et signal sonore configurable.
- **Preuves photo automatiques** : sauvegarde de la capture caméra à chaque pointage, consultable depuis le détail du passage.
- **Tickets de stationnement** : génération et export de reçus `.txt`.
- **Lecture de plaque en direct** : rectangle sur la voiture, rectangle `LICENSE PLATE` sur la plaque et numéro lu directement sur le flux caméra.
- **Tarification & tickets** : grille tarifaire, simulateur, montant estimé des véhicules présents, ticket affiché à la sortie, impression et export `.txt`.
- **Rapports & Graphiques** : jauge d'occupation, affluence horaire, recettes des 7 derniers jours, véhicules les plus fréquents, export CSV (Excel).

## Lancement

```bash
python main.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```
