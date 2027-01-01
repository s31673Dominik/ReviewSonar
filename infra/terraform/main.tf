terraform {
  required_version = ">= 1.5.0"

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}

  subscription_id                 = var.subscription_id
  resource_provider_registrations = "none"
}

resource "azurerm_resource_group" "reviewsonar" {
  name     = "rg-reviewsonar"
  location = var.location
}

resource "azurerm_container_app_environment" "reviewsonar" {
  name                = "cae-reviewsonar"
  location            = azurerm_resource_group.reviewsonar.location
  resource_group_name = azurerm_resource_group.reviewsonar.name
}

resource "azurerm_container_app" "reviewsonar" {
  name                         = "ca-reviewsonar"
  container_app_environment_id = azurerm_container_app_environment.reviewsonar.id
  resource_group_name          = azurerm_resource_group.reviewsonar.name
  revision_mode                = "Single"

  ingress {
    external_enabled = true
    target_port      = 8501
    transport        = "auto"

    traffic_weight {
      percentage      = 100
      latest_revision = true
    }
  }

  template {
    min_replicas = 0
    max_replicas = 1

    container {
      name   = "reviewsonar"
      image  = "ghcr.io/s31673dominik/reviewsonar:latest"
      cpu    = 0.5
      memory = "1Gi"
    }
  }
}

output "application_url" {
  description = "Publiczny adres aplikacji ReviewSonar"
  value       = "https://${azurerm_container_app.reviewsonar.ingress[0].fqdn}"
}