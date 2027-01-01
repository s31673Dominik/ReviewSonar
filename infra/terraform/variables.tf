variable "subscription_id" {
  description = "Identyfikator subskrypcji Azure"
  type        = string
  sensitive   = true
}

variable "location" {
  description = "Region wdrożenia Azure"
  type        = string
  default     = "polandcentral"
}