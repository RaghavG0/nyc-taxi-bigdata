-- Q03. Top pickup zones by demand (zone = original round(lat,2)_round(lon,2) cell).
SELECT
  pickup_zone,
  COUNT(*)                                          AS trips,
  ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)  AS pct_of_trips,
  ROUND(AVG(pickup_latitude), 4)                    AS centroid_lat,
  ROUND(AVG(pickup_longitude), 4)                   AS centroid_lon,
  ROUND(AVG(trip_duration), 1)                      AS avg_duration_s,
  ROUND(AVG(distance_km), 2)                        AS avg_distance_km,
  RANK() OVER (ORDER BY COUNT(*) DESC)              AS demand_rank
FROM `${TRIPS}`
WHERE pickup_date BETWEEN DATE '${START_DATE}' AND DATE '${END_DATE}'
GROUP BY pickup_zone
QUALIFY demand_rank <= 20
ORDER BY demand_rank
