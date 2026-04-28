import time
import random
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def evaluate_canary_metrics(traffic_pct):
    # Simulate an evaluation metric (e.g., accuracy, latency success rate)
    # Most of the time it is good, but might fail randomly
    score = random.uniform(0.7, 1.0)
    logger.info(f"Traffic at {traffic_pct}% -> Metric Score: {score:.2f}")
    return score

def canary_deployment(threshold=0.75):
    logger.info("Starting Canary Deployment...")
    logger.info("Current Staging Traffic: 100% (v1 - old)")
    
    stages = [5, 25, 50, 100]
    
    for pct in stages:
        logger.info(f"Routing {pct}% of traffic to Canary (v2)...")
        time.sleep(1) # Simulate time passing
        
        score = evaluate_canary_metrics(pct)
        
        if score < threshold:
            logger.error(f"Canary metric ({score:.2f}) is below threshold ({threshold}).")
            rollback()
            return False
            
    logger.info("Canary deployment successful! 100% traffic routed to v2.")
    return True

def rollback():
    logger.warning("Initiating Rollback...")
    logger.info("Traffic rolled back to 100% for v1 (old). Canary deployment aborted.")

if __name__ == "__main__":
    success = canary_deployment(threshold=0.75)
    if not success:
        exit(1)
